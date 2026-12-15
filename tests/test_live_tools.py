from datetime import datetime, timedelta, timezone
import io
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from agents.research import live_tools


NOW = datetime(2026, 11, 26, 20, 0, tzinfo=timezone.utc)
SEOUL = {"name": "서울", "latitude": 37.5665, "longitude": 126.978,
         "timezone": "Asia/Seoul", "country": "대한민국", "country_code": "KR", "admin1": "서울",
         "population": 10349312}


def forecast(zone="Asia/Seoul", offset=32400):
    return {
        "timezone": zone, "utc_offset_seconds": offset,
        "daily": {
            "time": [(datetime(2026, 11, 26) + timedelta(days=i)).date().isoformat() for i in range(9)],
            "weather_code": [0, 1, 61, 3, 0, 0, 0, 0, 0],
            "temperature_2m_min": [float(i) for i in range(9)],
            "temperature_2m_max": [float(i + 10) for i in range(9)],
            "precipitation_probability_max": [0, 10, 80, 10, 0, 0, 0, 0, 0],
        },
    }


class LiveToolTests(unittest.TestCase):
    def setUp(self):
        self.client = NS(beta=NS(messages=NS(create=Mock())))
        self.tools = live_tools.LiveTools(self.client, {})
        self.clock = patch.object(live_tools, "_utcnow", return_value=NOW)
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def call(self, name, **arguments):
        return json.loads(self.tools.execute(name, json.dumps(arguments)))

    def test_specs_are_strict_parameter_objects(self):
        for spec in self.tools.specs:
            schema = spec["parameters"]
            self.assertEqual(spec["type"], "function")
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(set(schema["required"]), set(schema["properties"]))
            self.assertNotIn("strict", spec)  # Not a RealtimeFunctionTool field.

    def test_tomorrow_uses_forecast_location_date_not_host_date_or_array_offset(self):
        self.tools._get_json = Mock(side_effect=[{"results": [SEOUL]}, forecast()])
        result = self.call("get_weather", location="서울", day_offset=1)
        self.assertTrue(result["ok"])
        self.assertEqual(result["local_date"], "2026-11-27")
        self.assertEqual(result["forecast_date"], "2026-11-28")
        self.assertEqual(result["temperature_min_c"], 2)
        self.assertEqual(result["precipitation_probability_max_percent"], 80)
        self.assertEqual(result["condition"], "약한 비")
        parameters = parse_qs(urlsplit(result["source_url"]).query)
        self.assertEqual(parameters["timezone"], ["auto"])
        self.assertEqual(parameters["forecast_days"], ["8"])
        self.client.beta.messages.create.assert_not_called()

    def test_explicit_foreign_city_uses_its_own_date(self):
        city = {**SEOUL, "name": "Los Angeles", "timezone": "America/Los_Angeles"}
        self.tools._get_json = Mock(side_effect=[{"results": [city]}, forecast("America/Los_Angeles", -28800)])
        result = self.call("get_weather", location="Los Angeles", day_offset=1)
        self.assertEqual(result["forecast_date"], "2026-11-27")
        self.assertEqual(result["temperature_min_c"], 1)

    def test_blank_location_uses_os_coordinates_without_geocoding(self):
        self.tools.settings["location_weather_consent"] = True
        location = {"ok": True, "latitude": 37.5665, "longitude": 126.978,
                    "accuracy_m": 250, "source": "Windows Geolocation", "timestamp": NOW.isoformat()}
        locator = Mock(return_value=location)
        self.tools._get_json = Mock(return_value=forecast())
        with patch.dict("sys.modules", {"agents.research.current_location": NS(locate=locator)}):
            result = self.call("get_weather", location="", day_offset=1)
        self.assertTrue(result["ok"])
        self.assertEqual(result["location"]["accuracy_m"], 250)
        self.assertEqual(result["location"]["source"], "Windows Geolocation")
        locator.assert_called_once_with(cancelled=self.tools.cancelled)
        self.tools._get_json.assert_called_once()
        self.assertTrue(self.tools._get_json.call_args.args[0].startswith("https://api.open-meteo.com/"))

    def test_missing_os_location_is_not_replaced_with_a_guessed_city(self):
        self.tools.settings["location_weather_consent"] = True
        self.tools._get_json = Mock()
        locator = Mock(return_value={"ok": False, "error": "permission_denied", "message": "위치 권한이 필요합니다."})
        with patch.dict("sys.modules", {"agents.research.current_location": NS(locate=locator)}):
            result = self.call("get_weather", location="", day_offset=1)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "permission_denied")
        self.assertEqual(result["location_error"], "permission_denied")
        self.tools._get_json.assert_not_called()

    def test_current_location_weather_requires_explicit_external_sharing_consent(self):
        self.tools._get_json = Mock()
        locator = Mock(return_value={"latitude": 37.5, "longitude": 127.0})
        for consent in (None, False, "true", 1):
            self.tools.settings["location_weather_consent"] = consent
            with patch.dict("sys.modules", {"agents.research.current_location": NS(locate=locator)}):
                result = self.call("get_weather", location="", day_offset=1)
            self.assertEqual(result["error"], "location_weather_consent_required")
            self.assertEqual(result["destination"], "https://api.open-meteo.com")
        locator.assert_not_called()
        self.tools._get_json.assert_not_called()

    def test_place_name_is_looked_up_only_with_consent_and_never_invented(self):
        location = {"latitude": 37.5512, "longitude": 126.9251, "source": "Windows location service"}
        address = {"address": {"quarter": "서교동", "borough": "마포구", "city": "서울특별시", "country": "대한민국"}}
        self.tools.settings["location_place_consent"] = True
        self.tools.settings["location_weather_consent"] = True
        self.tools._get_json = Mock(side_effect=[address, forecast(), OSError(), forecast()])
        with patch.dict(live_tools._place_cache, clear=True):
            with patch.dict("sys.modules", {"agents.research.current_location": NS(locate=Mock(return_value=location))}):
                result = self.call("get_current_location")
                weather = self.call("get_weather", location="", day_offset=0)
                live_tools._place_cache.clear()
                unnamed = self.call("get_weather", location="", day_offset=0)
        self.assertEqual(result["name"], "서울특별시 마포구 서교동")
        url = urlsplit(self.tools._get_json.call_args_list[0].args[0])
        self.assertEqual(url.hostname, "nominatim.openstreetmap.org")
        self.assertEqual(parse_qs(url.query)["lat"], ["37.551"])
        self.assertEqual(weather["location"]["name"], "서울특별시 마포구 서교동")
        self.assertEqual(self.tools._get_json.call_count, 4)  # cached name, then a failed lookup
        self.assertEqual(unnamed["location"]["name"], "위도 37.5512, 경도 126.9251")

    def test_local_location_lookup_does_not_require_external_sharing_consent(self):
        location = {"latitude": 37.5, "longitude": 127.0, "source": "Windows location service"}
        self.tools._get_json = Mock()
        with patch.dict("sys.modules", {"agents.research.current_location": NS(locate=Mock(return_value=location))}):
            result = self.call("get_current_location")
        self.assertTrue(result["ok"])
        self.assertEqual(result["latitude"], 37.5)
        self.tools._get_json.assert_not_called()

    def test_weather_preserves_location_failure_reason_without_requesting_forecast(self):
        self.tools.settings["location_weather_consent"] = True
        self.tools._get_json = Mock()
        for error, status in (("location_no_data", "NoData"),
                              ("location_permission_denied", "Disabled"),
                              ("location_timeout", "Initializing")):
            with self.subTest(error=error):
                locator = Mock(return_value={"error": error, "status": status,
                    "provider": "WinRT Geolocator", "message": "정확한 위치 조회 오류"})
                with patch.dict("sys.modules", {"agents.research.current_location": NS(locate=locator)}):
                    result = self.call("get_weather", location="", day_offset=1)
                self.assertEqual(result["error"], error)
                self.assertEqual(result["location_error"], error)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["provider"], "WinRT Geolocator")
                self.assertFalse(result["ok"])
        self.tools._get_json.assert_not_called()

    def test_cancellation_is_forwarded_to_locator_and_prevents_weather_request(self):
        self.tools.settings["location_weather_consent"] = True
        self.tools._get_json = Mock()
        cancelled = [False]
        self.tools.cancelled = lambda: cancelled[0]
        observed = []
        def locate(*, cancelled):
            observed.append(cancelled)
            return {"error": "cancelled", "message": "취소됨"}
        locator = Mock(side_effect=locate)
        with patch.dict("sys.modules", {"agents.research.current_location": NS(locate=locator)}):
            result = self.call("get_weather", location="", day_offset=1)
        self.assertEqual(result["error"], "cancelled")
        self.assertIs(observed[0], self.tools.cancelled)
        self.tools._get_json.assert_not_called()

    def test_ambiguous_city_requires_clarification_and_never_forecasts(self):
        candidates = [{**SEOUL, "name": "Springfield", "country": "United States"},
                      {**SEOUL, "name": "Springfield", "country": "Canada", "latitude": 49.1}]
        self.tools._get_json = Mock(return_value={"results": candidates})
        result = self.call("get_weather", location="Springfield", day_offset=0)
        self.assertEqual(result["error"], "ambiguous_location")
        self.assertEqual(len(result["candidates"]), 2)
        self.tools._get_json.assert_called_once()

    def test_short_korean_city_name_retries_official_name_instead_of_hamlet(self):
        hamlet = {**SEOUL, "name": "수원", "admin1": "전라남도", "latitude": 35.29, "longitude": 126.73}
        del hamlet["population"]
        city = {**SEOUL, "name": "수원시", "admin1": "경기도", "latitude": 37.2, "longitude": 127.0,
                "population": 1242724}
        self.tools._get_json = Mock(side_effect=[{"results": [hamlet]}, {"results": [city]}, forecast()])
        result = self.call("get_weather", location="수원, 대한민국", day_offset=0)
        self.assertTrue(result["ok"])
        names = [parse_qs(urlsplit(call.args[0]).query)["name"][0]
                 for call in self.tools._get_json.call_args_list[:2]]
        self.assertEqual(names, ["수원", "수원시"])
        self.assertIn("latitude=37.2", self.tools._get_json.call_args_list[2].args[0])

    def test_big_korean_city_is_asked_for_by_its_official_name_at_once(self):
        city = {**SEOUL, "name": "부산광역시", "admin1": "부산광역시", "population": 3678555}
        self.tools._get_json = Mock(side_effect=[{"results": [city]}, forecast()])
        self.assertTrue(self.call("get_weather", location="부산", day_offset=0)["ok"])
        self.assertEqual(parse_qs(urlsplit(self.tools._get_json.call_args_list[0].args[0]).query)["name"], ["부산광역시"])

    def test_full_korean_address_uses_its_city(self):
        city = {**SEOUL, "name": "성남시", "admin1": "경기도", "population": 900000}
        self.tools._get_json = Mock(side_effect=[{}, {"results": [city]}, forecast()])
        result = self.call("get_weather", location="경기도 성남시 분당구 판교역로", day_offset=0)
        self.assertTrue(result["ok"])
        self.assertEqual((result["location"]["name"], result["location"]["requested_location"]),
                         ("성남시", "경기도 성남시 분당구 판교역로"))
        names = [parse_qs(urlsplit(call.args[0]).query)["name"][0]
                 for call in self.tools._get_json.call_args_list[:2]]
        self.assertEqual(names, ["경기도 성남시 분당구 판교역로", "성남시"])

    def test_dominant_city_wins_over_same_prefix_villages(self):
        village = {**SEOUL, "name": "Séouléo", "country": "카메룬", "latitude": 10.85, "longitude": 14.1,
                   "population": 882}
        self.tools._get_json = Mock(side_effect=[{"results": [village, {**SEOUL, "name": "서울특별시"}]}, forecast()])
        self.assertTrue(self.call("get_weather", location="Seoul", day_offset=0)["ok"])
        self.assertIn("latitude=37.5665", self.tools._get_json.call_args_list[1].args[0])

    def test_geocoding_is_cached_but_forecast_is_fetched_again(self):
        self.tools._get_json = Mock(side_effect=[{"results": [SEOUL]}, forecast(), forecast()])
        self.assertTrue(self.call("get_weather", location="서울", day_offset=0)["ok"])
        self.assertTrue(self.call("get_weather", location="서울", day_offset=1)["ok"])
        self.assertEqual(self.tools._get_json.call_count, 3)

    def test_invalid_weather_arguments_do_not_make_requests(self):
        self.tools._get_json = Mock()
        for day in (True, -1, 8, 1.0, "1"):
            self.assertEqual(self.call("get_weather", location="서울", day_offset=day)["error"], "invalid_arguments")
        self.assertEqual(json.loads(self.tools.execute("get_weather", '{"location":"서울","day_offset":1,"day_offset":2}'))["error"], "invalid_arguments")
        self.assertEqual(json.loads(self.tools.execute("get_weather", '[]'))["error"], "invalid_arguments")
        self.assertEqual(self.call("open_notepad", command="something")["error"], "invalid_arguments")
        self.tools._get_json.assert_not_called()

    def test_forecast_missing_date_or_null_fields_are_not_fabricated(self):
        data = forecast()
        data["daily"]["time"] = []
        self.tools._get_json = Mock(side_effect=[{"results": [SEOUL]}, data])
        result = self.call("get_weather", location="서울", day_offset=1)
        self.assertEqual(result["error"], "forecast_unavailable")

    def searched(self, text="확인한 최신 정보입니다.", stop_reason="end_turn"):
        return NS(stop_reason=stop_reason, content=[
            NS(type="server_tool_use", id="srv_1", name="web_search", input={"query": "오늘 소식"}),
            NS(type="web_search_tool_result", tool_use_id="srv_1", content=[
                NS(type="web_search_result", url="https://example.org/extra", title="추가 출처"),
                NS(type="web_search_result", url="https://example.org/source", title="검색 출처"),
            ]),
            NS(type="text", text=text, citations=[
                NS(type="web_search_result_location", url="https://example.org/source", title="공식 출처"),
                NS(type="web_search_result_location", url="javascript:alert(1)", title="제외"),
            ]),
        ])

    def test_search_uses_live_web_tool_and_returns_cited_and_consulted_sources(self):
        self.tools.settings["search_model"] = "fixture-search-model"
        self.client.beta.messages.create.return_value = self.searched()
        result = self.call("web_search", query="오늘 소식")
        self.assertTrue(result["ok"])
        self.assertEqual(result["answer"], "확인한 최신 정보입니다.")
        self.assertEqual(result["source"], "Claude web search")
        self.client.beta.messages.create.assert_called_once()
        request = self.client.beta.messages.create.call_args.kwargs
        self.assertEqual(request["tools"], [{"type": "web_search_20260209", "name": "web_search", "max_uses": 8,
                                             "user_location": {"type": "approximate", "country": "KR",
                                                               "timezone": "Asia/Seoul"}}])
        for rule in ("서로 독립된 출처 두 곳 이상", "가장 최근에 게시·갱신된 것", "조회수, 리뷰 수, 평점", "확인하지 못한 내용을 구분"):
            self.assertIn(rule, request["system"])
        self.assertEqual(request["model"], "fixture-search-model")
        self.assertEqual(request["messages"], [{"role": "user", "content": "오늘 소식"}])
        self.assertIn("실제 웹 검색", request["system"])
        self.assertEqual([source["url"] for source in result["sources"]],
                         ["https://example.org/source", "https://example.org/extra"])
        self.assertTrue(result["sources"][0]["cited"])
        self.assertFalse(result["sources"][1]["cited"])

    def test_search_is_grounded_in_the_pc_location_only_when_allowed_and_known(self):
        self.client.beta.messages.create.return_value = self.searched()
        system = lambda: self.client.beta.messages.create.call_args.kwargs["system"]
        where = Mock(return_value={"ok": True, "name": "가상시 가상구"})
        with patch.object(self.tools, "_current_location", where), \
                patch.dict(live_tools._location_failed, at=float("-inf")):
            self.call("web_search", query="근처 맛집")
            where.assert_not_called()
            self.tools.settings["search_use_location"] = True
            self.call("web_search", query="근처 맛집")
            self.assertIn("Windows 위치 조회 결과): 가상시 가상구.", system())
            self.assertIn("질문에 지역이 있으면 그 지역만", system())
            where.return_value = {"ok": False, "error": "location_no_data"}
            for _ in range(2):
                self.assertTrue(self.call("web_search", query="근처 맛집")["ok"])
                self.assertNotIn("Windows 위치 조회 결과", system())
            self.assertEqual(where.call_count, 2)       # a failing lookup is not repeated at once

    def test_search_cannot_claim_success_without_a_completed_search_call(self):
        failed_search = NS(type="web_search_tool_result", tool_use_id="srv_1",
                           content=NS(type="web_search_tool_result_error", error_code="unavailable"))
        answer = NS(type="text", text="추측한 답변", citations=None)
        refused = self.searched()
        refused.stop_reason = "refusal"
        silent = self.searched(text=" ")
        for reply in (NS(stop_reason="end_turn", content=[answer]),
                      NS(stop_reason="end_turn", content=[failed_search, answer]),
                      NS(stop_reason="end_turn", content=[]), refused, silent):
            with self.subTest(reply=reply):
                self.client.beta.messages.create.return_value = reply
                result = self.call("web_search", query="현재 정보")
                self.assertFalse(result["ok"])
                self.assertEqual(result["error"], "search_unavailable")

    def test_paused_search_is_resumed_with_its_own_content_a_bounded_number_of_times(self):
        paused = NS(stop_reason="pause_turn", content=[
            NS(type="server_tool_use", id="srv_0", name="web_search", input={"query": "오늘 소식"})])
        self.client.beta.messages.create.side_effect = [paused, self.searched()]
        result = self.call("web_search", query="오늘 소식")
        self.assertTrue(result["ok"])
        first, second = [entry.kwargs["messages"] for entry in self.client.beta.messages.create.call_args_list]
        self.assertEqual(first, [{"role": "user", "content": "오늘 소식"}])
        self.assertEqual(second, first + [{"role": "assistant", "content": paused.content}])
        self.client.beta.messages.create.reset_mock()
        self.client.beta.messages.create.side_effect = None
        self.client.beta.messages.create.return_value = self.searched(stop_reason="pause_turn")
        self.assertEqual(self.call("web_search", query="오늘 소식")["error"], "search_unavailable")
        self.assertEqual(self.client.beta.messages.create.call_count, 3)

    def test_cancellation_before_and_after_requests_discards_result(self):
        self.tools.cancelled = lambda: True
        self.assertEqual(self.call("web_search", query="뉴스")["error"], "cancelled")
        self.client.beta.messages.create.assert_not_called()
        cancelled = [False]
        self.tools.cancelled = lambda: cancelled[0]
        def finish_request(**kwargs):
            cancelled[0] = True
            return self.searched(text="should not be returned")
        self.client.beta.messages.create.side_effect = finish_request
        self.assertEqual(self.call("web_search", query="뉴스")["error"], "cancelled")

    def test_notepad_only_launches_the_fixed_program(self):
        with patch.object(live_tools.subprocess, "Popen", return_value=NS(pid=123)) as launch:
            result = self.call("open_notepad")
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "launch_requested")
        launch.assert_called_once_with(["notepad.exe"], shell=False)


class HttpBoundaryTests(unittest.TestCase):
    def test_http_size_and_timeout_and_cleanup(self):
        tools = live_tools.LiveTools(None, {})
        class Response(io.BytesIO):
            headers = {}
        response = Response(b"x" * (live_tools._MAX_RESPONSE_BYTES + 1))
        opener = Mock()
        opener.open.return_value = response
        tools._opener = opener
        with self.assertRaises(live_tools._InvalidData):
            tools._get_json("https://api.open-meteo.com/v1/forecast?latitude=0&longitude=0")
        self.assertTrue(response.closed)
        self.assertEqual(opener.open.call_args.kwargs["timeout"], live_tools._HTTP_TIMEOUT)

    def test_unknown_host_is_not_requested(self):
        tools = live_tools.LiveTools(None, {})
        tools._opener = Mock()
        with self.assertRaises(live_tools._InvalidData):
            tools._get_json("https://example.org/private")
        tools._opener.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
