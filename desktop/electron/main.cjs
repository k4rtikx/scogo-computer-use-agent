"use strict";

const path = require("node:path");
const fs = require("node:fs");
const http = require("node:http");
const zlib = require("node:zlib");
const { spawn } = require("node:child_process");
const {
  app,
  BrowserWindow,
  dialog,
  Menu,
  Tray,
  globalShortcut,
  ipcMain,
  nativeImage,
  screen,
  session,
  shell,
} = require("electron");

// A named launcher or an explicitly selected profile owns its environment.
// Keep provider routes, credentials and input permissions out of this file.
function loadLocalDesktopPreferences() {
  const env = process.env;
  if (env.npm_lifecycle_event !== "start" || env.OPENSKYDIVE_HOME ||
      (env.OPENSKYDIVE_MODE && env.OPENSKYDIVE_MODE !== "real")) return;
  const dir = path.resolve(__dirname, "..");
  let local;
  try {
    local = require("node:util").parseEnv(fs.readFileSync(path.join(dir, ".env.local"), "utf8"));
  } catch (error) {
    if (error.code === "ENOENT") return;
    throw error;
  }
  for (const key of ["OPENSKYDIVE_HOME", "OPENSKYDIVE_PYTHON"]) {
    if (local[key] && env[key] === undefined) env[key] = path.resolve(dir, local[key]);
  }
  const port = local.OPENSKYDIVE_DAEMON_PORT;
  if (port && env.OPENSKYDIVE_DAEMON_PORT === undefined) {
    if (!/^[1-9]\d{0,4}$/.test(port) || Number(port) > 65535) throw new Error("Invalid local daemon port");
    env.OPENSKYDIVE_DAEMON_PORT = port;
  }
  for (const key of [
    "OPENSKYDIVE_HUD_ALLOW_CAPTURE", "OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE",
    "OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE", "OPENSKYDIVE_HOLO_4BIT",
  ]) {
    if (env[key] === undefined && local[key] === "1") env[key] = "1";
  }
}

const OPEN_SETTINGS_ON_START = process.env.OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE === "1";
loadLocalDesktopPreferences();

const DAEMON_HOST = process.env.OPENSKYDIVE_DAEMON_HOST || "127.0.0.1";
const DAEMON_PORT = Number(process.env.OPENSKYDIVE_DAEMON_PORT || 9998);
const DAEMON_HTTP = `http://${DAEMON_HOST}:${DAEMON_PORT}`;
const DAEMON_WS = `ws://${DAEMON_HOST}:${DAEMON_PORT}/ws`;
const RUN_MODE = (process.env.OPENSKYDIVE_MODE || "real").toLowerCase();
const VISION_ONLY = RUN_MODE !== "demo" && process.env.OPENSKYDIVE_VISION_ONLY === "1";
const GATEWAY_URL = RUN_MODE === "demo" ? "" : process.env.OPENSKYDIVE_GATEWAY_URL || "";
const GATEWAY_TOKEN = process.env.OPENSKYDIVE_GATEWAY_TOKEN || "";
const REALTIME_MODE = (process.env.OPENSKYDIVE_REALTIME || "0") === "1";
const EMBEDDED_PROVIDER = RUN_MODE === "demo" ? "mock" : process.env.OPENSKYDIVE_PROVIDER || "";
const AUTO_SPAWN = (process.env.OPENSKYDIVE_AUTO_SPAWN || "1") !== "0";
const VITE_DEV_URL = process.env.VITE_DEV_SERVER_URL || "";

const SHARE_HUD = RUN_MODE === "real" && process.env.OPENSKYDIVE_HUD_ALLOW_CAPTURE === "1";
const SHARE_SETTINGS = SHARE_HUD && process.env.OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE === "1";
const ORB_COLLAPSED_SIZE = 92;

let hudWin = null;
let settingsWin = null;
let overlayWin = null;
let overlayHideTimer = null;
let tray = null;
let daemonProc = null;
let staticServer = null;
let uiBaseUrl = "";
let isQuitting = false;
let orbAnchor = null; // { right, bottom } in screen DIP coordinates

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".json": "application/json; charset=utf-8",
};

// ------------------------------------------------------------------ PNG Icon Generator (zero deps)
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i += 1) {
    c ^= buf[i];
    for (let k = 0; k < 8; k += 1) {
      c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, "ascii");
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crc]);
}

function createOrbIcon(size = 32) {
  const raw = Buffer.alloc((size * 4 + 1) * size);
  const cx = (size - 1) / 2;
  const cy = (size - 1) / 2;
  const radius = size * 0.44;

  for (let y = 0; y < size; y += 1) {
    const rowStart = y * (size * 4 + 1);
    raw[rowStart] = 0; // filter: none
    for (let x = 0; x < size; x += 1) {
      const dx = x - cx;
      const dy = y - cy;
      const dist = Math.sqrt(dx * dx + dy * dy);
      const px = rowStart + 1 + x * 4;
      if (dist > radius + 1.0) {
        raw[px] = 0;
        raw[px + 1] = 0;
        raw[px + 2] = 0;
        raw[px + 3] = 0;
        continue;
      }
      const aa = Math.max(0, Math.min(1, radius + 0.6 - dist));
      const t = Math.max(0, Math.min(1, (x + y) / (2 * size)));
      // Deep sky cyan -> vivid indigo orb gradient with specular highlight.
      let r = Math.round(14 + (99 - 14) * t);
      let g = Math.round(165 + (102 - 165) * t);
      let b = Math.round(233 + (241 - 233) * t);

      // Soft inner specular glow (top-left).
      const hx = x - (cx - radius * 0.34);
      const hy = y - (cy - radius * 0.34);
      const hDist = Math.sqrt(hx * hx + hy * hy);
      const glow = Math.max(0, 1 - hDist / (radius * 0.68));
      const glowSq = glow * glow;
      r = Math.min(255, Math.round(r + (255 - r) * glowSq * 0.72));
      g = Math.min(255, Math.round(g + (255 - g) * glowSq * 0.72));
      b = Math.min(255, Math.round(b + (255 - b) * glowSq * 0.72));

      // Subtle bright ring edge.
      if (dist > radius - 1.4 && dist <= radius + 0.2) {
        r = Math.min(255, Math.round(r * 0.7 + 186 * 0.3));
        g = Math.min(255, Math.round(g * 0.7 + 230 * 0.3));
        b = Math.min(255, Math.round(b * 0.7 + 253 * 0.3));
      }

      raw[px] = r;
      raw[px + 1] = g;
      raw[px + 2] = b;
      raw[px + 3] = Math.round(255 * aa);
    }
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const png = Buffer.concat([
    sig,
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", zlib.deflateSync(raw)),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
  return nativeImage.createFromBuffer(png);
}

// ------------------------------------------------------------------ Static UI Server
function startDistStaticServer() {
  return new Promise((resolve, reject) => {
    if (VITE_DEV_URL) {
      uiBaseUrl = VITE_DEV_URL.replace(/\/$/, "");
      resolve(uiBaseUrl);
      return;
    }
    const distDir = path.resolve(__dirname, "..", "dist");
    const distReal = fs.existsSync(distDir) ? fs.realpathSync(distDir) : distDir;

    staticServer = http.createServer((req, res) => {
      try {
        const parsed = new URL(req.url || "/", "http://127.0.0.1");
        let pathname = decodeURIComponent(parsed.pathname || "/");
        if (pathname.includes("\0")) {
          res.writeHead(400);
          res.end("Bad request");
          return;
        }
        if (pathname === "/" || pathname === "") {
          pathname = "/hud.html";
        }
        const relPosix = pathname.replace(/^\/+/, "");
        const candidate = path.resolve(distReal, relPosix);
        if (!fs.existsSync(candidate)) {
          res.writeHead(404);
          res.end("Not found");
          return;
        }
        const fileReal = fs.realpathSync(candidate);
        const rel = path.relative(distReal, fileReal);
        if (!rel || rel.startsWith("..") || path.isAbsolute(rel)) {
          res.writeHead(403);
          res.end("Forbidden");
          return;
        }
        const stat = fs.statSync(fileReal);
        if (!stat.isFile()) {
          res.writeHead(404);
          res.end("Not found");
          return;
        }
        const ext = path.extname(fileReal).toLowerCase();
        res.writeHead(200, {
          "Content-Type": MIME_TYPES[ext] || "application/octet-stream",
          "Cache-Control": "no-cache",
          "X-Content-Type-Options": "nosniff",
          "Content-Security-Policy": [
            "default-src 'self'", "script-src 'self'", "style-src 'self' 'unsafe-inline'",
            "img-src 'self' data: blob:", "media-src 'self' blob:", "worker-src 'self' blob:",
            `connect-src 'self' ${new URL(DAEMON_HTTP).origin} ${new URL(DAEMON_WS).origin}`,
            "object-src 'none'", "base-uri 'none'", "frame-ancestors 'none'",
          ].join("; "),
        });
        const stream = fs.createReadStream(fileReal);
        stream.on("error", () => {
          if (!res.headersSent) {
            res.writeHead(500);
          }
          res.end();
        });
        stream.pipe(res);
      } catch (_) {
        if (!res.headersSent) {
          res.writeHead(400);
        }
        res.end("Bad request");
      }
    });

    staticServer.on("error", reject);
    staticServer.listen(0, "127.0.0.1", () => {
      const addr = staticServer.address();
      uiBaseUrl = `http://127.0.0.1:${addr.port}`;
      resolve(uiBaseUrl);
    });
  });
}

// ------------------------------------------------------------------ Local Python Daemon
function resolvePythonExecutable() {
  if (process.env.OPENSKYDIVE_PYTHON && fs.existsSync(process.env.OPENSKYDIVE_PYTHON)) {
    return process.env.OPENSKYDIVE_PYTHON;
  }
  const repoRoot = path.resolve(__dirname, "..", "..");
  const candidates =
    process.platform === "win32"
      ? [path.join(repoRoot, ".venv", "Scripts", "python.exe"), "python"]
      : [path.join(repoRoot, ".venv", "bin", "python"), "python3", "python"];
  for (const c of candidates) {
    if (c === "python" || c === "python3" || fs.existsSync(c)) {
      return c;
    }
  }
  return "python";
}

function checkDaemonHealth() {
  return new Promise((resolve) => {
    const req = http.get(`${DAEMON_HTTP}/api/health`, { timeout: 1200 }, (res) => {
      let data = "";
      res.setEncoding("utf8");
      res.on("data", (s) => { if (data.length < 4096) data += s; });
      res.on("error", () => resolve(false));
      res.on("end", () => {
        try {
          const info = JSON.parse(data);
          if (res.statusCode !== 200 || info.ok !== true) return resolve(false);
          // Never attach a sandbox HUD to an existing real-desktop daemon.
          const expected = RUN_MODE === "demo" ? "virtual" : RUN_MODE;
          if (info.runtime !== expected || (VISION_ONLY && !info.vision_only)) {
            return resolve("incompatible");
          }
          resolve(true);
        } catch {
          resolve(false);
        }
      });
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function ensureDaemonRunning() {
  if (!["demo", "virtual", "real", "browser"].includes(RUN_MODE)) {
    throw new Error("Unknown OPENSKYDIVE_MODE. Choose demo, virtual, browser or real.");
  }
  const health = await checkDaemonHealth();
  if (health === "incompatible") throw new Error("客户端已在另一种模式运行。请先退出旧客户端，或改用其他 OPENSKYDIVE_DAEMON_PORT。");
  if (health === true) return;
  if (!AUTO_SPAWN) {
    throw new Error("未连接到指定的本地服务。请检查运行模式和端口。");
  }
  if (RUN_MODE === "browser") {
    throw new Error("请先启动带有 --browser 参数的客户端服务。");
  }
  const repoRoot = path.resolve(__dirname, "..", "..");
  const py = resolvePythonExecutable();
  const args = [
    "-m",
    "openskydive",
    "daemon",
    "--host",
    DAEMON_HOST,
    "--port",
    String(DAEMON_PORT),
  ];
  if (RUN_MODE === "demo") {
    args.push("--demo");
  } else if (RUN_MODE === "virtual") {
    args.push("--virtual");
  }
  if (VISION_ONLY) args.push("--vision-only");
  if (REALTIME_MODE) {
    args.push("--realtime");
  }
  if (GATEWAY_URL) {
    args.push("--gateway-url", GATEWAY_URL);
  } else if (RUN_MODE === "demo") {
    args.push("--embedded-gateway");
    if (EMBEDDED_PROVIDER) {
      args.push("--provider", EMBEDDED_PROVIDER);
    }
  } else if (EMBEDDED_PROVIDER) {
    args.push("--provider", EMBEDDED_PROVIDER);
  }

  const childEnv = { ...process.env, PYTHONUTF8: "1", OPENSKYDIVE_SHELL_PID: String(process.pid) };
  if (RUN_MODE === "demo") {
    delete childEnv.OPENSKYDIVE_GATEWAY_URL;
    delete childEnv.OPENSKYDIVE_GATEWAY_TOKEN;
  } else if (GATEWAY_TOKEN) {
    childEnv.OPENSKYDIVE_GATEWAY_TOKEN = GATEWAY_TOKEN;
  }

  console.log(`[openskydive] starting local daemon: ${py} ${args.join(" ")}`);
  let exitedEarly = false;
  daemonProc = spawn(py, args, {
    cwd: repoRoot,
    stdio: ["ignore", "pipe", "pipe"],
    env: childEnv,
    windowsHide: true,
  });

  daemonProc.on("error", (err) => {
    exitedEarly = true;
    daemonProc = null;
    console.error(`[openskydive] failed to spawn local daemon (${py}): ${err.message}`);
  });
  daemonProc.stdout.on("data", (buf) => {
    process.stdout.write(`[daemon] ${buf}`);
  });
  daemonProc.stderr.on("data", (buf) => {
    process.stderr.write(`[daemon] ${buf}`);
  });
  daemonProc.on("exit", (code) => {
    exitedEarly = true;
    daemonProc = null;
    if (code !== null && code !== 0) {
      console.error(`[openskydive] daemon exited with code ${code}`);
    }
  });

  const attempts = 75;
  for (let i = 0; i < attempts && !exitedEarly; i += 1) {
    if ((await checkDaemonHealth()) === true) return;
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error("无法启动本地服务。请检查 Python 环境、端口和运行模式。");
}

function hardenWebContents(win, allowedOrigin) {
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.webContents.on("will-navigate", (ev, url) => {
    if (new URL(url).origin !== new URL(allowedOrigin).origin) {
      ev.preventDefault();
    }
  });
}

// ------------------------------------------------------------------ Overlay Window
function createOverlayWindow(baseUrl) {
  if (RUN_MODE === "demo") {
    return;
  }
  const display = screen.getPrimaryDisplay();
  const { x, y, width, height } = display.bounds;

  overlayWin = new BrowserWindow({
    x,
    y,
    width,
    height,
    transparent: true,
    frame: false,
    thickFrame: false,
    autoHideMenuBar: true,
    resizable: false,
    movable: false,
    minimizable: false,
    maximizable: false,
    fullscreenable: false,
    focusable: false,
    skipTaskbar: true,
    hasShadow: false,
    alwaysOnTop: true,
    show: false,
    backgroundColor: "#00000000",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  overlayWin.removeMenu();
  hardenWebContents(overlayWin, baseUrl);
  overlayWin.setIgnoreMouseEvents(true, { forward: true });
  // Annotations are mapped to the full display, including the Windows taskbar.
  overlayWin.setAlwaysOnTop(true, process.platform === "win32" ? "screen-saver" : "floating");
  if (process.platform === "win32") overlayWin.setBounds(display.bounds, false);
  overlayWin.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  if (process.env.OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE !== "1") {
    try {
      overlayWin.setContentProtection(true);
    } catch (_) {
      // ignore
    }
  } else {
    console.log("[openskydive] Annotations are visible to screen capture.");
  }

  overlayWin.loadURL(`${baseUrl}/overlay.html`);
  overlayWin.on("closed", () => {
    overlayWin = null;
    if (overlayHideTimer) {
      clearTimeout(overlayHideTimer);
      overlayHideTimer = null;
    }
  });
}

// ------------------------------------------------------------------ Floating Orb Window
function clampBoundsToDisplay(x, y, width, height) {
  const refPoint = { x: Math.round(x + width / 2), y: Math.round(y + height / 2) };
  const display = screen.getDisplayNearestPoint(refPoint);
  const wa = display.workArea;
  const maxX = wa.x + wa.width - width;
  const maxY = wa.y + wa.height - height;
  return {
    x: Math.round(Math.max(wa.x + 4, Math.min(x, Math.max(wa.x + 4, maxX - 4)))),
    y: Math.round(Math.max(wa.y + 4, Math.min(y, Math.max(wa.y + 4, maxY - 4)))),
    width: Math.round(width),
    height: Math.round(height),
  };
}

function resetHudPosition() {
  if (!hudWin || hudWin.isDestroyed()) return;
  const { width, height } = hudWin.getBounds();
  const wa = screen.getPrimaryDisplay().workArea;
  const x = wa.x + Math.max(4, wa.width - width - 24);
  const y = wa.y + Math.max(4, wa.height - height - 28);
  orbAnchor = { right: x + width, bottom: y + height };
  hudWin.setPosition(x, y, false);
}

function createHudWindow(baseUrl) {
  const display = screen.getPrimaryDisplay();
  const wa = display.workArea;
  const width = ORB_COLLAPSED_SIZE;
  const height = ORB_COLLAPSED_SIZE;
  const x = Math.round(wa.x + wa.width - width - 24);
  const y = Math.round(wa.y + wa.height - height - 28);
  orbAnchor = { right: x + width, bottom: y + height };

  hudWin = new BrowserWindow({
    title: "OpenSkydive HUD",
    icon: createOrbIcon(64),
    x,
    y,
    width,
    height,
    minWidth: 64,
    minHeight: 64,
    transparent: true,
    frame: false,
    thickFrame: false,
    autoHideMenuBar: true,
    resizable: false,
    maximizable: false,
    minimizable: false,
    fullscreenable: false,
    hasShadow: false,
    alwaysOnTop: true,
    skipTaskbar: true,
    show: false,
    backgroundColor: "#00000000",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  hudWin.removeMenu();
  hardenWebContents(hudWin, baseUrl);
  hudWin.setAlwaysOnTop(true, "pop-up-menu");
  hudWin.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });

  if (RUN_MODE === "real" && !SHARE_HUD) {
    try {
      hudWin.setContentProtection(true);
    } catch (_) {
      // ignore
    }
  }

  hudWin.webContents.on("did-fail-load", (_e, code, desc, url) => {
    console.error(`[openskydive] Orb UI failed to load ${url}: (${code}) ${desc}`);
  });
  hudWin.webContents.on("console-message", (event) => {
    if (event.level === "warning" || event.level === "error") {
      console.error(`[orb console] ${event.message}`);
    }
  });

  hudWin.once("ready-to-show", () => {
    if (hudWin && !hudWin.isDestroyed()) {
      hudWin.showInactive();
      console.log("[openskydive] Orb ready at bottom right. Ctrl/Cmd + Shift + Space opens input.");
      if (SHARE_HUD) console.log("[openskydive] Screen capture includes the orb, tasks and approval prompts.");
      if (SHARE_SETTINGS) console.log("[openskydive] Settings are visible to screen capture.");
      if (SHARE_SETTINGS && OPEN_SETTINGS_ON_START) openSettingsWindow();
    }
  });

  hudWin.on("close", (ev) => {
    if (!isQuitting) {
      ev.preventDefault();
      hudWin.hide();
    }
  });

  hudWin.loadURL(`${baseUrl}/hud.html`);
  hudWin.on("closed", () => {
    hudWin = null;
  });
}

// ------------------------------------------------------------------ Standalone Settings Window
function openSettingsWindow() {
  if (!uiBaseUrl) return;
  if (settingsWin && !settingsWin.isDestroyed()) {
    if (settingsWin.isMinimized()) settingsWin.restore();
    settingsWin.show();
    settingsWin.focus();
    return;
  }

  const display = screen.getPrimaryDisplay();
  const wa = display.workArea;
  const width = Math.min(900, Math.max(540, wa.width - 48));
  const height = Math.min(820, Math.max(500, wa.height - 48));
  const x = Math.round(wa.x + (wa.width - width) / 2);
  const y = Math.round(wa.y + Math.max(24, (wa.height - height) / 2));

  settingsWin = new BrowserWindow({
    title: "OpenSkydive 设置",
    icon: createOrbIcon(64),
    x,
    y,
    width,
    height,
    minWidth: 540,
    minHeight: 500,
    frame: false,
    autoHideMenuBar: true,
    transparent: false,
    resizable: true,
    show: false,
    backgroundColor: "#0b0f19",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  settingsWin.removeMenu();
  hardenWebContents(settingsWin, uiBaseUrl);

  // Sharing the orb alone must keep configuration details protected.
  if (RUN_MODE === "real" && !SHARE_SETTINGS) {
    try {
      settingsWin.setContentProtection(true);
    } catch (_) {
      // ignore
    }
  }

  settingsWin.once("ready-to-show", () => {
    if (settingsWin && !settingsWin.isDestroyed()) {
      settingsWin.show();
      settingsWin.focus();
    }
  });

  settingsWin.on("close", (ev) => {
    if (!isQuitting) {
      ev.preventDefault();
      settingsWin.hide();
    }
  });

  settingsWin.on("closed", () => {
    settingsWin = null;
  });

  settingsWin.loadURL(`${uiBaseUrl}/settings.html`);
}

// ------------------------------------------------------------------ System Tray & Context Menus
function showAndFocusInput() {
  if (!hudWin || hudWin.isDestroyed()) {
    if (uiBaseUrl) createHudWindow(uiBaseUrl);
  }
  if (hudWin && !hudWin.isDestroyed()) {
    hudWin.show();
    hudWin.focus();
    hudWin.webContents.send("hud:focus-input");
  }
}

function triggerVoiceInput() {
  if (!hudWin || hudWin.isDestroyed()) {
    if (uiBaseUrl) createHudWindow(uiBaseUrl);
  }
  if (hudWin && !hudWin.isDestroyed()) {
    if (!hudWin.isVisible()) hudWin.showInactive();
    hudWin.webContents.send("hud:toggle-voice");
  }
}

function buildTrayMenu() {
  const visible = Boolean(hudWin && !hudWin.isDestroyed() && hudWin.isVisible());
  const pinned = Boolean(hudWin && !hudWin.isDestroyed() && hudWin.isAlwaysOnTop());
  return Menu.buildFromTemplate([
    {
      label: "展开文字输入  (Ctrl+Shift+Space)",
      click: () => showAndFocusInput(),
    },
    {
      label: "语音输入  (Ctrl+Shift+V)",
      click: () => triggerVoiceInput(),
    },
    {
      label: "紧急停止任务  (Ctrl+Shift+X)",
      click: () => {
        if (hudWin && !hudWin.isDestroyed()) {
          hudWin.webContents.send("hud:emergency-stop", { reason: "tray" });
        }
      },
    },
    { type: "separator" },
    {
      label: "将悬浮球移回主屏右下角",
      click: () => {
        resetHudPosition();
        showAndFocusInput();
      },
    },
    {
      label: visible ? "隐藏悬浮球" : "显示悬浮球",
      click: () => {
        if (!hudWin || hudWin.isDestroyed()) {
          if (uiBaseUrl) createHudWindow(uiBaseUrl);
          return;
        }
        if (hudWin.isVisible()) {
          hudWin.hide();
        } else {
          hudWin.showInactive();
        }
      },
    },
    {
      label: "置顶悬浮球",
      type: "checkbox",
      checked: pinned,
      click: () => {
        if (!hudWin || hudWin.isDestroyed()) return;
        const next = !hudWin.isAlwaysOnTop();
        hudWin.setAlwaysOnTop(next, next ? "pop-up-menu" : "normal");
        hudWin.webContents.send("hud:pin-changed", next);
      },
    },
    { type: "separator" },
    {
      label: "设置...",
      click: () => openSettingsWindow(),
    },
    {
      label: "Web 调试台",
      click: () => shell.openExternal(DAEMON_HTTP),
    },
    { type: "separator" },
    {
      label: "退出 OpenSkydive",
      click: () => {
        isQuitting = true;
        app.quit();
      },
    },
  ]);
}

function createSystemTray() {
  if (tray) return;
  tray = new Tray(createOrbIcon(32));
  tray.setToolTip("OpenSkydive — 点击展开输入，右键打开菜单");
  tray.on("click", () => {
    showAndFocusInput();
  });
  tray.on("right-click", () => {
    tray.popUpContextMenu(buildTrayMenu());
  });
  if (process.platform === "darwin") {
    tray.setContextMenu(buildTrayMenu());
  }
}

// ------------------------------------------------------------------ Global Shortcuts & IPC
function registerShortcuts() {
  globalShortcut.register("CommandOrControl+Shift+Space", () => {
    if (!hudWin || hudWin.isDestroyed()) return;
    // The orb starts expanded without focus. The first shortcut should
    // accept typing, even though the popover is already visible.
    if (!hudWin.isVisible() || !hudWin.isFocused()) {
      showAndFocusInput();
    } else {
      hudWin.webContents.send("hud:toggle-input");
    }
  });

  globalShortcut.register("CommandOrControl+Shift+V", () => {
    triggerVoiceInput();
  });

  globalShortcut.register("CommandOrControl+Shift+X", () => {
    if (hudWin && !hudWin.isDestroyed()) {
      hudWin.webContents.send("hud:emergency-stop", { reason: "hotkey" });
    }
  });
}

function setupIpc() {
  ipcMain.handle("skydive:config", () => ({
    daemonHttp: DAEMON_HTTP,
    daemonWs: DAEMON_WS,
    runMode: RUN_MODE,
    shareHud: SHARE_HUD,
    shareSettings: SHARE_SETTINGS,
    platform: process.platform,
    alwaysOnTop: hudWin && !hudWin.isDestroyed() ? hudWin.isAlwaysOnTop() : true,
  }));

  ipcMain.on("hud:set-layout", (_event, layout) => {
    if (!hudWin || hudWin.isDestroyed()) return;
    const width = Math.max(ORB_COLLAPSED_SIZE, Math.min(540, Math.round(Number(layout?.width || ORB_COLLAPSED_SIZE))));
    const height = Math.max(ORB_COLLAPSED_SIZE, Math.min(560, Math.round(Number(layout?.height || ORB_COLLAPSED_SIZE))));
    const cur = hudWin.getBounds();
    if (!orbAnchor) {
      orbAnchor = { right: cur.x + cur.width, bottom: cur.y + cur.height };
    }
    const targetX = orbAnchor.right - width;
    const targetY = orbAnchor.bottom - height;
    const clamped = clampBoundsToDisplay(targetX, targetY, width, height);
    hudWin.setResizable(true);
    hudWin.setBounds(clamped, false);
    hudWin.setResizable(false);
  });

  ipcMain.on("hud:move-by", (_event, delta) => {
    if (!hudWin || hudWin.isDestroyed()) return;
    const dx = Math.round(Number(delta?.dx || 0));
    const dy = Math.round(Number(delta?.dy || 0));
    if (dx === 0 && dy === 0) return;
    const cur = hudWin.getBounds();
    const clamped = clampBoundsToDisplay(cur.x + dx, cur.y + dy, cur.width, cur.height);
    hudWin.setPosition(clamped.x, clamped.y, false);
    orbAnchor = { right: clamped.x + clamped.width, bottom: clamped.y + clamped.height };
  });

  ipcMain.on("hud:context-menu", (_event, state) => {
    if (!hudWin || hudWin.isDestroyed()) return;
    const st = state || {};
    const template = [
      {
        label: st.expanded ? "收起输入框" : "展开文字输入  (Ctrl+Shift+Space)",
        click: () => {
          if (hudWin && !hudWin.isDestroyed()) {
            hudWin.focus();
            hudWin.webContents.send("hud:toggle-input");
          }
        },
      },
      {
        label: st.micOn ? "停止录音并识别  (Ctrl+Shift+V)" : "语音输入  (Ctrl+Shift+V)",
        click: () => triggerVoiceInput(),
      },
    ];

    if (st.active) {
      template.push({ type: "separator" });
      if (st.paused) {
        template.push({
          label: "▶ 继续执行任务",
          click: () => {
            if (hudWin && !hudWin.isDestroyed()) {
              hudWin.webContents.send("hud:toggle-pause-resume");
            }
          },
        });
      }
      template.push({
        label: "■ 紧急停止任务  (Ctrl+Shift+X)",
        click: () => {
          if (hudWin && !hudWin.isDestroyed()) {
            hudWin.webContents.send("hud:emergency-stop", { reason: "context_menu" });
          }
        },
      });
    }

    template.push(
      { type: "separator" },
      {
        label: "设置...",
        click: () => openSettingsWindow(),
      },
      {
        label: "置顶悬浮球",
        type: "checkbox",
        checked: Boolean(hudWin.isAlwaysOnTop()),
        click: () => {
          if (!hudWin || hudWin.isDestroyed()) return;
          const next = !hudWin.isAlwaysOnTop();
          hudWin.setAlwaysOnTop(next, next ? "pop-up-menu" : "normal");
          hudWin.webContents.send("hud:pin-changed", next);
        },
      },
      {
        label: "录制轨迹数据 (IR)",
        type: "checkbox",
        checked: Boolean(st.recording),
        click: () => {
          if (hudWin && !hudWin.isDestroyed()) {
            hudWin.webContents.send("hud:toggle-recording");
          }
        },
      },
      {
        label: "隐藏悬浮球到托盘",
        click: () => {
          if (hudWin && !hudWin.isDestroyed()) hudWin.hide();
        },
      },
      { type: "separator" },
      {
        label: "退出 OpenSkydive",
        click: () => {
          isQuitting = true;
          app.quit();
        },
      },
    );

    const menu = Menu.buildFromTemplate(template);
    menu.popup({ window: hudWin });
  });

  ipcMain.on("settings:open", () => {
    openSettingsWindow();
  });

  ipcMain.on("settings:close", () => {
    if (settingsWin && !settingsWin.isDestroyed()) {
      settingsWin.hide();
    }
  });

  ipcMain.on("settings:minimize", () => {
    if (settingsWin && !settingsWin.isDestroyed()) {
      settingsWin.minimize();
    }
  });

  ipcMain.on("hud:minimize", () => {
    if (hudWin && !hudWin.isDestroyed()) hudWin.hide();
  });

  // A button in the HUD can itself become the active typing target. Yield
  // focus before dispatching task text, corrections or an approved input.
  ipcMain.handle("hud:yield-focus", async (event) => {
    const win = hudWin;
    if (!win || win.isDestroyed() || event.sender !== win.webContents) return false;
    // Keep the settings draft, but remove it from the foreground stack before
    // releasing the orb. Otherwise it can become the first observation.
    const settingsVisible = settingsWin && !settingsWin.isDestroyed() && settingsWin.isVisible();
    if (settingsVisible) settingsWin.hide();
    if (win.isFocused()) {
      win.blur();
      if (win.isFocused()) {
        win.hide();
        win.showInactive();
      }
      await new Promise((resolve) => setTimeout(resolve, 45));
    }
    return !win.isDestroyed() && !win.isFocused() &&
      (!settingsWin || settingsWin.isDestroyed() || !settingsWin.isVisible());
  });

  ipcMain.on("hud:release-focus", () => {
    if (hudWin && !hudWin.isDestroyed() && hudWin.isFocused()) {
      hudWin.blur();
    }
  });

  ipcMain.on("hud:toggle-pin", () => {
    if (!hudWin || hudWin.isDestroyed()) return;
    const next = !hudWin.isAlwaysOnTop();
    hudWin.setAlwaysOnTop(next, next ? "pop-up-menu" : "normal");
    hudWin.webContents.send("hud:pin-changed", next);
  });

  ipcMain.on("hud:open-inspector", () => {
    shell.openExternal(DAEMON_HTTP);
  });

  ipcMain.on("hud:quit", () => {
    isQuitting = true;
    app.quit();
  });

  ipcMain.on("overlay:push", (_event, payload) => {
    if (!overlayWin || overlayWin.isDestroyed()) return;
    overlayWin.webContents.send("overlay:event", payload);
    const kind = payload && payload.kind;
    if (kind === "auto_overlay" || kind === "annotation") {
      if (!overlayWin.isVisible()) {
        overlayWin.showInactive();
        if (process.platform === "win32") overlayWin.setBounds(screen.getPrimaryDisplay().bounds, false);
      }
      const ttl = Math.max(
        900,
        Number(
          (payload.item && payload.item.ttl_ms) ||
            (payload.annotation && payload.annotation.ttl_ms) ||
            (kind === "annotation" ? 4000 : 1400),
        ),
      );
      if (overlayHideTimer) clearTimeout(overlayHideTimer);
      overlayHideTimer = setTimeout(() => {
        overlayHideTimer = null;
        if (overlayWin && !overlayWin.isDestroyed() && overlayWin.isVisible()) {
          overlayWin.hide();
        }
      }, ttl + 250);
    } else if (kind === "clear") {
      if (overlayHideTimer) {
        clearTimeout(overlayHideTimer);
        overlayHideTimer = null;
      }
      if (overlayWin.isVisible()) {
        overlayWin.hide();
      }
    }
  });
}

// ------------------------------------------------------------------ Lifecycle
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    showAndFocusInput();
  });

  app.whenReady().then(async () => {
    Menu.setApplicationMenu(null);
    // Allow microphone access seamlessly for voice input.
    session.defaultSession.setPermissionRequestHandler((_webContents, permission, callback) => {
      if (permission === "media" || permission === "audioCapture") {
        callback(true);
        return;
      }
      callback(false);
    });

    setupIpc();
    const baseUrl = await startDistStaticServer();
    console.log(`[openskydive] UI server ready at ${baseUrl}`);
    try {
      await ensureDaemonRunning();
    } catch (error) {
      dialog.showErrorBox("OpenSkydive", error.message);
      app.quit();
      return;
    }
    if (RUN_MODE === "real") createOverlayWindow(baseUrl);
    createHudWindow(baseUrl);
    createSystemTray();
    registerShortcuts();

    app.on("activate", () => {
      showAndFocusInput();
    });

    // Remote sessions can remove a display or change the primary display's scale.
    const refreshDisplays = () => {
      if (hudWin && !hudWin.isDestroyed()) {
        const b = hudWin.getBounds();
        const visible = screen.getAllDisplays().some(({ workArea: w }) =>
          b.x >= w.x && b.y >= w.y && b.x + b.width <= w.x + w.width && b.y + b.height <= w.y + w.height
        );
        if (!visible) resetHudPosition();
      }
      if (overlayWin && !overlayWin.isDestroyed()) {
        const { x, y, width, height } = screen.getPrimaryDisplay().bounds;
        overlayWin.setBounds({ x, y, width, height });
      }
    };
    screen.on("display-removed", refreshDisplays);
    screen.on("display-metrics-changed", refreshDisplays);
  });

  app.on("before-quit", () => {
    isQuitting = true;
  });

  app.on("will-quit", () => {
    globalShortcut.unregisterAll();
    if (tray) {
      tray.destroy();
      tray = null;
    }
    if (staticServer) {
      try {
        staticServer.close();
      } catch (_) {
        // ignore
      }
    }
    if (daemonProc && !daemonProc.killed) {
      try {
        daemonProc.kill();
      } catch (_) {
        // ignore
      }
    }
  });

  app.on("window-all-closed", () => {
    // Keep alive in system tray until explicit Quit.
  });
}
