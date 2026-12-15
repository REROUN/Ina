'use strict';

// The installed official Playwright implementation owns the extension protocol.
// This adapter only supplies exact profile options and publishes its local pipe.
async function connect(config, core) {
  const tools = core.tools;
  if (typeof tools?.resolveCLIConfigForMCP !== 'function' ||
      typeof tools?.createBrowserWithInfo !== 'function') throw new Error('unsupported_sdk');
  const options = {
    extension: true, browser: 'chrome', profileDirName: config.profileDirectory,
    executablePath: config.executablePath, userDataDir: config.userDataDir,
    background: config.background === true, tabGroup: true,
  };
  const resolved = await tools.resolveCLIConfigForMCP(options, {});
  return await tools.createBrowserWithInfo(resolved, {clientName: 'Ina', clientVersion: '1.0'},
    options, {title: 'Ina', workspaceDir: config.workspaceDir});
}

module.exports = {connect};

if (require.main === module) {
  const readline = require('node:readline');
  const path = require('node:path');
  const input = readline.createInterface({input: process.stdin, terminal: false});
  let started = false, stopped = false, session;
  const stop = async () => {
    if (stopped) return;
    stopped = true;
    try { await session?.browser?.unbind(); } catch {}
    // Attached official CDP browser.close disconnects its relay, not Chrome.
    try { await session?.browser?.close(); } catch {}
    process.exit(0);
  };
  input.once('close', stop);
  process.once('SIGTERM', stop);
  process.once('SIGINT', stop);
  input.on('line', async line => {
    if (started) return;
    started = true;
    try {
      if (!process.env.PLAYWRIGHT_MCP_EXTENSION_TOKEN) throw new Error('token_required');
      const config = JSON.parse(line);
      if (!/^Default$|^Profile [0-9]+$/.test(config.profileDirectory)) throw new Error('profile_invalid');
      const core = require(path.join(config.packagePath, 'lib', 'coreBundle.js'));
      session = await connect(config, core);
      if (stopped) return;
      process.stdout.write(JSON.stringify({ready: true, endpoint: session.endpoint}) + '\n');
    } catch {
      // SDK messages can contain the token-bearing connect-page URL. Never emit them.
      process.stdout.write('{"ready":false}\n');
      await stop();
    }
  });
}
