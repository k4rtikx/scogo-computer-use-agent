"use strict";

const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("skydiveShell", {
  getConfig: () => ipcRenderer.invoke("skydive:config"),
  setOrbLayout: (layout) => ipcRenderer.send("hud:set-layout", layout),
  moveOrbBy: (dx, dy) => ipcRenderer.send("hud:move-by", { dx, dy }),
  showOrbContextMenu: (state) => ipcRenderer.send("hud:context-menu", state),
  openSettings: () => ipcRenderer.send("settings:open"),
  closeSettings: () => ipcRenderer.send("settings:close"),
  minimizeSettings: () => ipcRenderer.send("settings:minimize"),
  minimizeHud: () => ipcRenderer.send("hud:minimize"),
  releaseFocus: () => ipcRenderer.send("hud:release-focus"),
  yieldFocus: () => ipcRenderer.invoke("hud:yield-focus"),
  togglePin: () => ipcRenderer.send("hud:toggle-pin"),
  openInspector: () => ipcRenderer.send("hud:open-inspector"),
  quit: () => ipcRenderer.send("hud:quit"),
  pushOverlay: (payload) => ipcRenderer.send("overlay:push", payload),
  onFocusInput: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("hud:focus-input", fn);
    return () => ipcRenderer.removeListener("hud:focus-input", fn);
  },
  onToggleInput: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("hud:toggle-input", fn);
    return () => ipcRenderer.removeListener("hud:toggle-input", fn);
  },
  onToggleVoice: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("hud:toggle-voice", fn);
    return () => ipcRenderer.removeListener("hud:toggle-voice", fn);
  },
  onTogglePauseResume: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("hud:toggle-pause-resume", fn);
    return () => ipcRenderer.removeListener("hud:toggle-pause-resume", fn);
  },
  onToggleRecording: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("hud:toggle-recording", fn);
    return () => ipcRenderer.removeListener("hud:toggle-recording", fn);
  },
  onEmergencyStop: (cb) => {
    const fn = (_e, data) => cb(data);
    ipcRenderer.on("hud:emergency-stop", fn);
    return () => ipcRenderer.removeListener("hud:emergency-stop", fn);
  },
  onPinChanged: (cb) => {
    const fn = (_e, pinned) => cb(Boolean(pinned));
    ipcRenderer.on("hud:pin-changed", fn);
    return () => ipcRenderer.removeListener("hud:pin-changed", fn);
  },
  onOverlayEvent: (cb) => {
    const fn = (_e, payload) => cb(payload);
    ipcRenderer.on("overlay:event", fn);
    return () => ipcRenderer.removeListener("overlay:event", fn);
  },
});
