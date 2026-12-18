// Run with node --experimental-strip-types desktop/tests/remote-visibility.test.mjs
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";
import vm from "node:vm";
import { DaemonClient } from "../src/shared/client.ts";

const main = readFileSync(new URL("../electron/main.cjs", import.meta.url), "utf8");
const require = createRequire(import.meta.url);
const bounds = { x: 0, y: 0, width: 1920, height: 1080 };
const noop = () => {};

// Exercise the actual IPC handlers without starting Electron or capturing pixels.
function desktop(hud, settings, { env: overrides, localFile } = {}) {
  const ipcMain = new EventEmitter();
  ipcMain.handle = (name, handler) => { ipcMain[name] = handler; };
  class Window extends EventEmitter {
    webContents = Object.assign(new EventEmitter(), { send: noop, setWindowOpenHandler: noop });
    visible = false;
    focused = false;
    protected = false;
    removeMenu = noop;
    setIgnoreMouseEvents = noop;
    setVisibleOnAllWorkspaces = noop;
    setAlwaysOnTop = noop;
    isAlwaysOnTop = () => true;
    isDestroyed = () => false;
    isVisible = () => this.visible;
    isFocused = () => this.focused;
    blur = () => { this.focused = false; };
    focus = () => { this.focused = true; };
    show = () => { this.visible = true; };
    showInactive = this.show;
    hide = () => { this.focused = this.visible = false; };
    setContentProtection = (value) => { this.protected = value; };
    setBounds = (value) => { this.bounds = value; };
    loadURL = () => { this.emit("ready-to-show"); };
  }
  const electron = {
    app: { requestSingleInstanceLock: () => false, quit: noop },
    BrowserWindow: Window, ipcMain, nativeImage: { createFromBuffer: noop },
    screen: { getPrimaryDisplay: () => ({ bounds, workArea: { ...bounds, height: 1032 } }) },
  };
  const env = { OPENSKYDIVE_HUD_ALLOW_CAPTURE: hud, OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE: settings, ...overrides };
  const windows = vm.runInNewContext(main + `
    uiBaseUrl = "http://localhost";
    setupIpc();
    createOverlayWindow(uiBaseUrl);
    createHudWindow(uiBaseUrl);
    ({ hudWin, overlayWin, get settingsWin() { return settingsWin; } });
  `, {
    process: { platform: "win32", env }, Buffer, __dirname: ".", setTimeout, clearTimeout,
    require: (name) => {
      if (name === "electron") return electron;
      if (name === "node:fs") return {
        ...require(name),
        readFileSync(file) {
          assert.match(file, /[\\/]\.env\.local$/);
          if (localFile === undefined) throw Object.assign(new Error("No local profile"), { code: "ENOENT" });
          return localFile;
        },
      };
      return require(name);
    },
  });
  const timeline = [];
  const client = new DaemonClient("", "", {
    onOverlay: (payload) => ipcMain.emit("overlay:push", {}, payload),
    onTimeline: (item) => timeline.push(item),
    onSnapshot: noop, onStatusPatch: noop, onConfirmRequest: noop,
  });
  const event = (type, data) => client.handleMessage({ type: "event", event: { type, data } });
  return { windows, ipcMain, client, event, timeline, env };
}

const localFile = [
  "OPENSKYDIVE_HUD_ALLOW_CAPTURE=1", "OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE=1",
  "OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE=1", "OPENSKYDIVE_DAEMON_PORT=17891",
  "OPENSKYDIVE_HOME=./example", "OPENSKYDIVE_PYTHON=./env/python",
  "OPENSKYDIVE_GATEWAY_URL=ws://example.invalid", "OPENSKYDIVE_VISION_ONLY=1",
  "OPENSKYDIVE_GATEWAY_TOKEN=unused", "NODE_OPTIONS=ignored", "OPENSKYDIVE_HOLO_4BIT=1",
].join("\n");

test("ordinary startup uses only local launch preferences and opens the regular HUD", () => {
  const { windows, ipcMain, env } = desktop(undefined, undefined, { env: { npm_lifecycle_event: "start" }, localFile });
  assert.equal(windows.hudWin.protected, false);
  assert.equal(windows.overlayWin.protected, false);
  assert.equal(windows.settingsWin, null);
  ipcMain.emit("settings:open");
  assert.equal(windows.settingsWin.protected, false);
  const config = ipcMain["skydive:config"]();
  assert.ok(config.shareHud && config.shareSettings);
  assert.equal(config.daemonHttp, "http://127.0.0.1:17891");
  assert.equal(env.OPENSKYDIVE_HOME, require("node:path").resolve("..", "example"));
  assert.equal(env.OPENSKYDIVE_PYTHON, require("node:path").resolve("..", "env", "python"));
  assert.equal(env.OPENSKYDIVE_HOLO_4BIT, "1");
  for (const key of ["OPENSKYDIVE_VISION_ONLY", "OPENSKYDIVE_GATEWAY_URL", "OPENSKYDIVE_GATEWAY_TOKEN", "NODE_OPTIONS"]) {
    assert.equal(env[key], undefined);
  }
});

test("missing local preferences, explicit protection and other launch modes stay isolated", () => {
  const plain = { npm_lifecycle_event: "start" };
  const noFile = desktop(undefined, undefined, { env: plain });
  assert.ok(noFile.windows.hudWin.protected && noFile.windows.overlayWin.protected);
  const explicit = desktop("0", undefined, {
    env: { ...plain, OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE: "0", OPENSKYDIVE_HOLO_4BIT: "0" }, localFile,
  });
  assert.equal(explicit.env.OPENSKYDIVE_HOLO_4BIT, "0");
  explicit.ipcMain.emit("settings:open");
  assert.ok(explicit.windows.hudWin.protected && explicit.windows.overlayWin.protected && explicit.windows.settingsWin.protected);
  for (const env of [{ npm_lifecycle_event: "start:vision" }, { ...plain, OPENSKYDIVE_MODE: "virtual" },
    { ...plain, OPENSKYDIVE_MODE: "demo" }, { ...plain, OPENSKYDIVE_HOME: "another-profile" }]) {
    const other = desktop(undefined, undefined, { env, localFile });
    assert.equal(other.ipcMain["skydive:config"]().shareSettings, false);
    assert.equal(other.env.OPENSKYDIVE_DAEMON_PORT, undefined);
    assert.equal(other.env.OPENSKYDIVE_PYTHON, undefined);
    assert.equal(other.env.OPENSKYDIVE_HOLO_4BIT, undefined);
  }
});

test("sharing settings requires both switches and hides the draft on handoff", async () => {
  for (const [hud, settings] of [["0", "0"], ["0", "1"], ["1", "0"], ["1", "1"]]) {
    const { windows, ipcMain } = desktop(hud, settings);
    const shared = hud === "1" && settings === "1";
    assert.equal(ipcMain["skydive:config"]().shareSettings, shared);
    assert.equal(!!windows.settingsWin, shared);
    if (!shared) ipcMain.emit("settings:open");
    const draft = windows.settingsWin;
    assert.equal(draft.protected, !shared);
    assert.equal(windows.hudWin.protected, hud !== "1");
    if (!shared) continue;
    windows.hudWin.focus();
    assert.equal(await ipcMain["hud:yield-focus"]({ sender: windows.hudWin.webContents }), true);
    assert.equal(draft.visible, false);
    assert.equal(windows.settingsWin, draft);
    assert.equal(windows.hudWin.visible, true);
    assert.equal(windows.hudWin.focused, false);
  }
});

test("Guide keeps the taskbar marker through done and idle until its timer expires", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { event, client, windows: { overlayWin } } = desktop("1", "1");
  event("annotation", { annotation: { ttl_ms: 4000, norm: { x: 453, y: 978 } } });
  event("done", { reason: "preview_only" });
  t.mock.timers.tick(8);
  event("state", { state: "idle", status: "done" });
  client.handleMessage({ type: "snapshot", data: { status: { state: "idle" }, settings: {} } });
  t.mock.timers.tick(3900);
  assert.equal(overlayWin.visible, true);
  assert.equal(overlayWin.bounds.height, 1080);
  t.mock.timers.tick(400);
  assert.equal(overlayWin.visible, false);
});

test("stop, another task, protection errors and explicit clear remove stale markers", () => {
  const { event, client, timeline, windows: { overlayWin } } = desktop("1", "1");
  for (const dismiss of [
    () => client.stop(),
    () => event("state", { state: "running", session_id: "next", task: "mark" }),
    () => event("state", { state: "idle", status: "cancelled" }),
    () => event("annotation_clear", {}),
    () => event("error", { code: "protected_document" }),
  ]) {
    event("annotation", { annotation: { ttl_ms: 4000 } });
    assert.equal(overlayWin.visible, true);
    dismiss();
    assert.equal(overlayWin.visible, false);
  }
  assert.equal(timeline.at(-1).code, "protected_document");
  assert.match(timeline.at(-1).text, /配置文件/);
  event("error", { code: "protected_screen", reason: "client_window" });
  assert.match(timeline.at(-1).text, /目标窗口/);
  event("error", { code: "protected_screen", reason: "protected_title" });
  assert.match(timeline.at(-1).text, /受保护/);
});
