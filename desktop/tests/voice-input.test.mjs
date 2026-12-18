// Run with node --experimental-strip-types desktop/tests/voice-input.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  CONNECTION_PRESETS, LOCAL_ASR, LOCAL_CONTINUOUS, LOCAL_GATEWAY, architectureFor, changeProfile, connectionDraft, connectionFields,
  canShareControls, draftVoice, editConnection, isFlashEndpoint, profileOf, resolveRecordedInput, settingsPatch, voiceInput, voiceRoute,
  localAsrError, speechEndpoint, usesLocalAsr,
} from "../src/shared/connection.ts";
import { DaemonClient, plannerSummary } from "../src/shared/client.ts";
import { holoFailure, holoSummary } from "../src/shared/holo.ts";
import { isLikelyVoiceNoiseWhenIdle, isVoiceStopCommand, VoiceAudioPipeline } from "../src/shared/audio.ts";

const gateway = { gateway_profile: "realtime", gateway_url: "http://localhost:9000" };

test("partial and final speech distinguish a button from a stop request", () => {
  for (const text of ["点击取消", "点击取消按钮。", "选择暂停", "打开停车场", "搜索暂停键", "输入取消",
                      "Click Stop", "click the Cancel button", "Press pause", "type stop", "点击“停止”", "点取消",
                      "按暂停", "输入“别动”", "type “hello, stop now”", "Click on the Stop"]) {
    assert.equal(isVoiceStopCommand(text), false, text);
  }
  for (const text of ["停止", "暂停一下！", "停停停。", "快停下", "别点取消", "不要动", "点击取消，停下！",
                      "Stop", "please stop", "Cancel", "abort", "freeze", "click here, stop now", "点击保存然后停",
                      "click Save stop", "click the button then stop", "Please stop what you are doing", "点击保存快停"]) {
    assert.equal(isVoiceStopCommand(text), true, text);
  }
  for (const text of ["上。", "下下下", "右右右右！", "点击暂停"]) assert.equal(isLikelyVoiceNoiseWhenIdle(text), false);
  for (const text of ["", "嗯", "啊啊啊"]) assert.equal(isLikelyVoiceNoiseWhenIdle(text), true);
});

test("local shortcuts, planner selection, returned proposals and client refusals stay distinct", () => {
  const timeline = [], status = {};
  const client = new DaemonClient("http://localhost", "ws://localhost/ws", {
    onTimeline: item => timeline.push(item.text), onOverlay: () => {},
    onStatusPatch: patch => Object.assign(status, patch),
  });
  const emit = (type, data) => client.handleMessage({ type: "event", event: { type, data } });
  emit("tier", { tier: "L0" });
  assert.equal(plannerSummary(status.planner, status.first_proposal), timeline[0]);
  emit("task", {});
  assert.equal(plannerSummary(status.planner, status.first_proposal), "");
  emit("tier", { tier: "L2" });
  emit("observation", { planner: "flash", path_start: true });
  emit("observation", { planner: "flash", path_start: false });
  assert.deepEqual(timeline, ["本轮选用 L0 本地快捷指令", "本轮选用 DeepSeek Flash"]);
  emit("model_proposal", { planner: "flash", kind: "click", label: "private label" });
  assert.match(timeline.at(-1), /Flash 已返回 click.*核验/);
  const first = timeline.at(-1);
  emit("user_message", { confirm: "approve" });
  assert.equal(plannerSummary(status.planner, status.first_proposal), first);
  for (const [cause, expected] of [["disabled", "禁用"], ["ambiguous", "重叠"], ["partial", "完整"],
                                   ["mismatch", "位置不一致"], ["distance", "太远"], ["unresolved", "原目标"]]) {
    emit("error", { code: "control_conflict", cause });
    assert.ok(timeline.at(-1).includes(expected), cause);
  }
  emit("error", { code: "control_changed", cause: "foreground_changed" });
  assert.match(timeline.at(-1), /前台窗口已切换/);
  emit("error", { code: "control_changed", cause: "pixels_changed" });
  assert.match(timeline.at(-1), /画面变了/);
  assert.equal(timeline.join("").includes("private label"), false);
  assert.equal(plannerSummary(status.planner, status.first_proposal), first);
  emit("user_message", {});
  assert.equal(plannerSummary(status.planner, status.first_proposal), "");
});

test("HD pointing is opt-in and follows the direct normalized output selection", () => {
  const draft = { ...connectionDraft(saved), provider: "openai", profile: null, output: "normalized" };
  assert.equal(draft.hdPoints, false);
  const patch = settingsPatch({ ...draft, hdPoints: true }, saved);
  assert.equal(patch.openai_hd_points, true);
  assert.equal(connectionDraft({ ...saved, ...patch }).hdPoints, true);
  assert.equal(settingsPatch({ ...draft, hdPoints: true, output: "pixel" }, saved).openai_hd_points, false);
  assert.ok(!("openai_hd_points" in settingsPatch({ ...draft, hdPoints: true, profile: "step" }, saved)));
});

test("Windows native clicks require an assisted A draft and an explicit opt-in", () => {
  const initial = { ...saved, windows_uia: { status: "idle", count: 0 } };
  const draft = { ...connectionDraft(initial), visionOnly: false, anchor: true, output: "normalized" };
  assert.equal(settingsPatch(draft, initial).windows_uia_actions, false);
  const enabled = { ...draft, nativeControls: true };
  const patch = settingsPatch(enabled, initial);
  assert.equal(patch.windows_uia_actions, true);
  assert.equal(patch.openai_tool_calling, false);
  assert.equal(connectionDraft({ ...initial, ...patch }).output, "normalized");
  for (const edits of [{ visionOnly: true }, { anchor: false }, { policy: "guide" }, { profile: "native-realtime" }]) {
    assert.equal(settingsPatch({ ...enabled, ...edits }, initial).windows_uia_actions, false);
  }
  assert.ok(!("windows_uia_actions" in settingsPatch(enabled, saved)));
});

test("sharing is independent of local anchoring and bound to the saved action recipient", () => {
  const initial = {
    ...saved, windows_uia: { status: "idle", count: 0 }, vision_only: false, share_controls: false,
    grounding_anchor: false, l2_base_url: "http://localhost:9001/v1", voice_input: "off",
  };
  for (const profile of [null, "step", "continuous"]) {
    const config = { ...initial, gateway_profile: profile || "auto", gateway_url: profile ? LOCAL_GATEWAY : "",
      connection: { mode: profile === "continuous" ? "realtime" : "step" } };
    const draft = connectionDraft(config);
    assert.equal(draft.shareControls, false);
    const enabled = editConnection(draft, { shareControls: true }, config);
    assert.equal(canShareControls(enabled, config), true);
    const patch = settingsPatch(enabled, config);
    assert.equal(patch.share_controls, true);
    assert.equal(patch.grounding_anchor, false);
    assert.equal(patch.windows_uia_actions, false);
    const reloaded = { ...config, ...patch };
    assert.equal(connectionDraft(reloaded).shareControls, true);
    assert.equal(changeProfile(enabled, profile === null ? "step" : null).shareControls, false);
    const changed = profile === null ? [{ provider: "codex" }, { model: "other" }, { baseUrl: "https://example.test" }, { tier: "L3" }]
      : [{ [profile === "continuous" ? "live" : "gateway"]: { url: "ws://localhost:8877", token: "" } }];
    for (const fields of [...changed, { visionOnly: true }]) {
      const next = editConnection(enabled, fields, reloaded);
      assert.equal(next.shareControls, false);
      assert.equal(settingsPatch({ ...next, shareControls: true }, reloaded).share_controls, false);
      const revert = Object.fromEntries(Object.keys(fields).map(key => [key, enabled[key]]));
      assert.equal(editConnection(next, revert, reloaded).shareControls, false);
    }
    const inactive = profile === null ? { gateway: { url: "http://localhost:7777", token: "" } } : { model: "inactive" };
    assert.equal(editConnection(enabled, { ...inactive, sttUrl: "http://localhost:7777" }, config).shareControls, true);
    assert.equal(canShareControls(enabled, { ...config, windows_uia: { status: "unavailable" } }), false);
    assert.ok(!("share_controls" in settingsPatch(enabled, { ...config, share_controls: undefined })));
  }
});

test("HUD explains a discarded locator suggestion and how to uncover a hidden target", () => {
  const timeline = [];
  const client = new DaemonClient("http://localhost", "ws://localhost/ws", {
    onTimeline: item => timeline.push(item.text), onOverlay: () => {},
  });
  client.handleMessage({ type: "event", event: { type: "grounding_rejected", data: { reason: "distance" } } });
  client.handleMessage({ type: "event", event: { type: "error", data: { code: "client_obscured" } } });
  assert.match(timeline[0], /Holo.*原位置/);
  assert.match(timeline[1], /未执行.*移开悬浮球/);
});

test("HUD confirmation alternatives address one request and never authorize an input", () => {
  const messages = [], timeline = [];
  const client = new DaemonClient("http://localhost", "ws://localhost/ws", { onTimeline: item => timeline.push(item.text) });
  client.send = message => { messages.push(message); return true; };
  for (const alternative of ["reobserve", "point", "clarify"]) {
    assert.equal(client.resolveConfirmation(true, "a", false, alternative), false);
    assert.equal(client.resolveConfirmation(false, "", false, alternative), false);
    assert.equal(client.resolveConfirmation(false, "a", true, alternative), true);
    assert.deepEqual(messages.pop(), { type: "confirm", request_id: "a", hud_click: true, approved: false, alternative });
    assert.equal(messages.length, 0);
  }
  client.handleMessage({ type: "event", event: { type: "reobserve", data: { reason: "control_retry" } } });
  assert.match(timeline[0], /重新查看/);
  for (const data of [{}, { control_hint_count: 0 }, { control_hint_count: 17 }]) {
    client.handleMessage({ type: "event", event: { type: "observation", data } });
  }
  assert.equal(timeline.length, 3);
  assert.match(timeline[1], /没有可共享/);
  assert.match(timeline[2], /17 条控件摘要/);
});

test("unverified results remain explicit in HUD and narration", () => {
  const timeline = [], speech = [];
  const client = new DaemonClient("http://localhost", "ws://localhost/ws", {
    onTimeline: item => timeline.push(item.text), onSpokenMessage: text => speech.push(text),
  });
  const finish = data => client.handleMessage({ type: "event", event: { type: "done", data } });
  finish({ verification: "unknown", text: "Sent" });
  finish({ verification: "unknown", reason: "preview_only", text: "请核对标注" });
  finish({ verification: "unknown", reason: "entry_checked", text_verification: "matched" });
  finish({ verification: "unknown", reason: "entry_checked", text_verification: "unknown", text: "Sent" });
  finish({ verification: "unknown", reason: "click_dispatched" });
  for (const effect of ["changed", "unchanged", "selected", "toggled"]) finish({ reason: "click_dispatched", effect });
  assert.deepEqual(timeline, ["结果待核对 · Sent", "请核对标注", "已在光标处核对输入文字，请确认目标文档。", "结果待核对 · Sent",
    "已发送一次点击，实际效果待核对。", "点击后画面有变化，请核对实际效果。", "已点击一次，未检测到画面变化，请核对。",
    "已点击一次，已核对目标处于选中状态。", "已点击一次，已核对开关状态发生变化。"]);
  assert.deepEqual(speech, timeline);
});

test("Flash desktop is an explicit direct output, isolated from other destinations and speech", () => {
  const saved = {
    provider: "deepseek", effective_base_url: "https://api.deepseek.com/v1", effective_model: "deepseek-flash",
    openai_tool_calling: false, openai_json_format: "normalized", openai_hd_points: true, voice_input: "off",
    l2_base_url: "http://localhost:8000", tier_mode: "auto", share_controls: true, windows_uia: { status: "ready" },
  };
  const prior = connectionDraft(saved);
  assert.equal(prior.output, "normalized");
  assert.equal(isFlashEndpoint(prior), true);
  const draft = editConnection(prior, { output: "flash", flashThinking: "low" }, saved);
  assert.equal(draft.shareControls, false);
  const patch = settingsPatch(draft, saved);
  assert.equal(patch.openai_tool_calling, false);
  assert.equal(patch.openai_json_format, "flash");
  assert.equal(patch.openai_hd_points, false);
  assert.equal(patch.tier_mode, "L3");
  assert.equal(patch.voice_input, "off");
  const reloaded = connectionDraft({ ...saved, ...patch });
  assert.equal(reloaded.output, "flash");
  assert.equal(reloaded.flashThinking, "low");
  for (const baseUrl of ["http://api.deepseek.com", "https://api.deepseek.com.proxy", "https://api.deepseek.com@other", "https://example.org"]) {
    assert.equal(editConnection(reloaded, { baseUrl }, saved).output, "normalized");
    assert.throws(() => settingsPatch({ ...draft, baseUrl }, saved), /DeepSeek/);
  }
  assert.equal(editConnection(draft, { model: "deepseek-chat" }, saved).output, "normalized");
  assert.equal(settingsPatch({ ...draft, output: "normalized" }, saved).flash_thinking, undefined);
  const gateway = settingsPatch({ ...draft, profile: "continuous" }, saved);
  assert.equal(gateway.flash_thinking, undefined);
  assert.equal(gateway.openai_json_format, undefined);
});

test("the daemon and the settings preview agree for current and legacy connections", () => {
  const cases = JSON.parse(readFileSync(new URL("../../tests/connection_cases.json", import.meta.url)));
  for (const [name, input, architecture, , voice] of cases) {
    const settings = { provider: "openai", ...input, has_stt_api_key: !!input.stt_api_key };
    assert.equal(architectureFor(profileOf(settings)), architecture, name);
    assert.equal(voiceRoute(settings), voice, name);
    assert.equal(usesLocalAsr(connectionDraft(settings), settings), name.startsWith("local-asr-"), name);
  }
  assert.equal(voiceInput({ ...gateway, connection: { voice: "off" } }), "off");
  assert.equal(resolveRecordedInput({ ...gateway, voice_input: "gateway" }, "off"), "unavailable");
});

const saved = {
  provider: "openai", effective_model: "vl", effective_base_url: "http://localhost:8000/v1",
  stt_base_url: "http://localhost:8178/v1", stt_model: "whisper-1", has_stt_api_key: true,
  policy: "strict", voice_input: "whisper", connection_revision: 7, vision_only: true,
};

test("local ASR uses the same unkeyed destination for test, save and reload without changing draft permissions", () => {
  const initial = { ...saved, voice_input: "off", stt_base_url: LOCAL_ASR + "/", voice_auto_send: false };
  const prior = connectionDraft(initial);
  const selected = { voice: "stream", sttUrl: LOCAL_ASR, sttKey: "", clearSttKey: true };
  for (const profile of [null, "step", "continuous"]) {
    const draft = editConnection(changeProfile(prior, profile), selected, initial);
    assert.equal(prior.voice, "off");
    assert.equal(usesLocalAsr(draft, initial), true);
    const endpoint = speechEndpoint(draft, initial);
    assert.deepEqual(endpoint, { stt_base_url: LOCAL_ASR, clear_stt_api_key: true });
    const patch = settingsPatch(draft, initial);
    assert.equal(patch.voice_auto_send, false);
    assert.equal(patch.voice_input, "stream");
    assert.equal(patch.stt_api_key, undefined);
    assert.equal(patch.clear_stt_api_key, true);
    assert.equal(patch.stt_base_url, endpoint.stt_base_url);
    const applied = { ...initial, ...patch, has_stt_api_key: false };
    assert.ok(usesLocalAsr(connectionDraft(applied), applied));
    const keyed = editConnection(draft, { sttKey: "manual" }, initial);
    assert.equal(usesLocalAsr(keyed, initial), false);
    assert.deepEqual(speechEndpoint(keyed, initial), { stt_base_url: LOCAL_ASR, stt_api_key: "manual" });
    const moved = editConnection(draft, { sttUrl: LOCAL_ASR + "/custom" }, initial);
    assert.equal(usesLocalAsr(moved, initial), false);
    assert.equal(settingsPatch(moved, initial).clear_stt_api_key, undefined);
    const inactive = settingsPatch({ ...draft, voice: "off" }, initial);
    assert.ok(!("clear_stt_api_key" in inactive || "stt_base_url" in inactive));
  }
  assert.match(localAsrError("port"), /17881/);
  assert.match(localAsrError("dependencies"), /pip install/);
});

test("Holo status distinguishes readiness, completed lookups and a failed cold start", () => {
  assert.equal(holoSummary({ state: "ready", completed: 0 }), "已就绪");
  assert.equal(holoSummary({ state: "ready", completed: 2, points: 1 }), "定位 2 次");
  assert.equal(holoSummary({ state: "loading", stage: "restarting" }), "重启中");
  assert.equal(holoSummary({ state: "loading", stage: "processor", recovery_attempted: true }), "重启中");
  const diagnostic = holoFailure({
    state: "failed",
    last_failure: { stage: "libraries", reason: "system_memory", os_error: 1455, exit_code: 1, raw: "private" },
  });
  assert.match(diagnostic, /准备推理环境/);
  assert.match(diagnostic, /系统错误 1455/);
  assert.match(diagnostic, /退出码 1/);
  assert.match(diagnostic, /虚拟内存/);
  assert.doesNotMatch(diagnostic, /private/);
  assert.match(holoFailure({ state: "failed", reason: "out_of_memory" }), /显存不足/);
});

test("Holo import failures identify the active interpreter, package and load step", () => {
  const missing = holoFailure({
    state: "failed", precision: "nf4",
    last_failure: { stage: "torch", reason: "missing_dependency", dependency: "torch", python: "3.12", exit_code: 1 },
  });
  assert.match(missing, /导入 PyTorch · Python 3\.12 · torch · 退出码 1/);
  assert.match(missing, /缺少依赖/);
  assert.doesNotMatch(missing, /量化依赖|bitsandbytes/);
  const incompatible = holoFailure({
    state: "failed", last_failure: { stage: "qwen", reason: "dependencies", dependency: "transformers" },
  });
  assert.match(incompatible, /导入 Qwen3\.5 模型/);
  assert.match(incompatible, /Qwen3_5ForConditionalGeneration/);
  const dll = holoFailure({
    state: "failed", last_failure: { stage: "transformers", reason: "dll", dependency: "torchvision", os_error: 126 },
  });
  assert.match(dll, /torchvision · 系统错误 126/);
});

test("Holo settings are local, explicit, reversible, and dormant on Codex", () => {
  const original = { ...saved, holo_supported: true, grounder_base_url: "http://old", grounder_model: "remote" };
  const empty = connectionDraft(original);
  assert.equal(empty.holoEnabled, false);
  assert.equal(empty.holoPath, "");
  assert.ok(!("grounder_base_url" in settingsPatch(empty, original)));
  const local = { ...empty, holoEnabled: true, holoPath: "model", holoPrecision: "nf4", holoLoad: "manual", holoIdle: "10" };
  const patch = settingsPatch(local, original);
  assert.equal(patch.grounder_base_url, "local://holo");
  assert.equal(patch.holo_idle_minutes, 10);
  const restored = { ...original, ...patch };
  const reloaded = connectionDraft(restored);
  assert.equal(reloaded.holoPath, "model");
  assert.equal(reloaded.holoPrecision, "nf4");
  assert.equal(reloaded.holoLoad, "manual");
  assert.equal(settingsPatch({ ...reloaded, holoEnabled: false }, restored).grounder_base_url, "");
  assert.ok(!("grounder_base_url" in settingsPatch({ ...local, provider: "codex" }, original)));
  assert.throws(() => settingsPatch({ ...local, holoIdle: "1.5" }, original), /空闲/);
  assert.throws(() => settingsPatch({ ...local, holoPath: "https://example.org" }, original), /目录/);
});

test("Codex saves only a model override, priority and an explicit speech route", () => {
  const prior = { ...saved, provider: "codex", codex_fast: true, model: "", effective_model: "gpt-6.3-astra",
    voice_input: "auto", l2_base_url: "http://localhost:8888/v1" };
  const draft = { ...connectionDraft(prior), apiKey: "unused", sttKey: "unused" };
  const patch = settingsPatch(draft, prior);
  assert.equal(patch.model, "");
  assert.equal(patch.codex_fast, true);
  for (const field of ["base_url", "api_key", "tier_mode", "monitor", "stt_api_key", "openai_tool_calling"]) {
    assert.equal(field in patch, false, field);
  }
  assert.equal(voiceRoute(patch), "off");
  const reloaded = connectionDraft({ ...prior, ...patch });
  assert.equal(reloaded.model, "");
  assert.equal(reloaded.codexFast, true);
  assert.equal(settingsPatch({ ...reloaded, codexFast: false }, prior).codex_fast, false);
  assert.equal("codex_fast" in settingsPatch(changeProfile(draft, "step"), prior), false);
  assert.equal(settingsPatch({ ...draft, voice: "whisper", sttKey: "speech" }, prior).stt_api_key, "speech");
});

test("switching recipes keeps drafts separate and never submits inactive credentials", () => {
  const direct = { ...connectionDraft(saved), apiKey: "direct-key", sttKey: "stt-key" };
  const step = { ...changeProfile(direct, "step"), gateway: { url: "ws://localhost:8701", token: "step-key" } };
  const live = { ...changeProfile(step, "native-realtime"), live: { url: "ws://localhost:8702", token: "live-key" } };
  const b = settingsPatch(live, saved);
  assert.equal(b.connection_revision, 7);
  assert.equal(b.gateway_profile, "native-realtime");
  assert.equal(b.gateway_token, "live-key");
  assert.equal(b.gateway_url, "ws://localhost:8702");
  for (const name of ["api_key", "voice_input", "stt_base_url", "stt_api_key", "stt_model", "local_fast_commands"]) {
    assert.equal(name in b, false, name);
  }
  const back = changeProfile(live, "step");
  assert.equal(draftVoice(back, saved), "whisper");
  const a = settingsPatch({ ...back, voice: "gateway" }, saved);
  assert.equal(a.gateway_token, "step-key");
  assert.equal(a.gateway_url, "ws://localhost:8701");
  assert.equal(a.voice_input, "gateway");
  assert.equal(a.temporal_context, false);
  assert.equal(a.policy, "strict");
  assert.ok(!("api_key" in a || "stt_api_key" in a || "stt_base_url" in a));
  const restored = settingsPatch(changeProfile(back, null), saved);
  assert.equal(restored.api_key, "direct-key");
  assert.equal(restored.stt_api_key, "stt-key");
  assert.equal(restored.gateway_url, "");
  assert.ok(!("gateway_token" in restored));
});

test("both drivers expose the same desktop controls without re-enabling shortcuts in vision-only mode", () => {
  for (const profile of [null, "step", "continuous", "native-realtime"]) {
    const draft = { ...changeProfile(connectionDraft(saved), profile),
      visionOnly: false, localFast: false, anchor: false, maxSteps: "12", stream: false };
    const patch = settingsPatch(draft, saved);
    assert.equal(patch.max_steps, 12);
    assert.equal(patch.stream_actions, false);
    assert.equal(patch.local_fast_commands, false);
    assert.equal(patch.grounding_anchor, false);
    const pure = settingsPatch({ ...draft, visionOnly: true, localFast: true, anchor: true }, saved);
    assert.ok(!("local_fast_commands" in pure || "grounding_anchor" in pure));
    const reload = connectionDraft({ ...saved, ...pure });
    assert.equal(reload.visionOnly, true);
    const changes = settingsPatch({ ...reload, visionOnly: false, localFast: true, anchor: true }, { ...saved, ...pure });
    const editable = connectionDraft({ ...saved, ...pure, ...changes });
    assert.equal(editable.visionOnly, false);
    assert.ok(editable.anchor && editable.localFast);
  }
});

test("invalid input combinations cannot be saved or silently changed to shared transcription", () => {
  const direct = connectionDraft(saved);
  assert.throws(() => settingsPatch({ ...direct, sttUrl: " " }, saved), /转写服务/);
  assert.throws(() => settingsPatch({ ...direct, voice: "clip" }, saved), /语音输入/);
  assert.throws(() => settingsPatch({ ...direct, maxSteps: "0" }, saved), /步数/);
  const clip = { ...changeProfile(direct, "step"), voice: "clip" };
  assert.equal(changeProfile(clip, null).voice, "off");
  assert.equal(settingsPatch(clip, saved).voice_input, "clip");
  assert.throws(() => settingsPatch({ ...clip, gateway: { url: " ", token: "" } }, saved), /网关地址/);
});

test("recipes resolve to existing connection fields and round trip without a preset flag", () => {
  const saved = { ...gateway, realtime: true, temporal_context: true, policy: "strict", api_key: "test" };
  const modules = CONNECTION_PRESETS.map(({ profile }) =>
    connectionFields(profile !== null, LOCAL_GATEWAY, profile ?? "auto", saved));
  assert.deepEqual(modules, [
    { gateway_url: "", gateway_profile: "auto", realtime: false, temporal_context: false },
    { gateway_url: LOCAL_GATEWAY, gateway_profile: "step", realtime: false, temporal_context: false },
    { gateway_url: LOCAL_GATEWAY, gateway_profile: "native-realtime", realtime: true, temporal_context: true },
    { gateway_url: LOCAL_GATEWAY, gateway_profile: "continuous", realtime: true, temporal_context: false },
  ]);
  for (const fields of modules) {
    assert.deepEqual(connectionFields(!!fields.gateway_url, fields.gateway_url, fields.gateway_profile, fields), fields);
  }
  assert.deepEqual(modules.map(voiceInput), ["transcribe", "probe", "native", "off"]);
  assert.equal(voiceInput({ ...modules[2], stt_base_url: "http://localhost:8178" }), "native");
  assert.equal(voiceInput({ ...modules[1], stt_base_url: "http://localhost:8178" }), "transcribe");
});

test("continuous video stays on independently of the saved previous-frame option", () => {
  const live = changeProfile(connectionDraft({ ...saved, temporal_context: true }), "continuous");
  assert.equal(live.previousFrame, false);
  for (const previousFrame of [true, false]) {
    const patch = settingsPatch({ ...live, previousFrame, voice: "native" }, saved);
    assert.equal(patch.temporal_context, previousFrame);
    assert.equal(patch.realtime, true);
    const reloaded = { ...saved, ...patch };
    const draft = connectionDraft(reloaded);
    assert.equal(draft.previousFrame, previousFrame);
    assert.equal(settingsPatch(draft, reloaded).temporal_context, previousFrame);
    assert.equal(settingsPatch(changeProfile(draft, "step"), reloaded).temporal_context, false);
    assert.equal(voiceInput(reloaded), "native");
  }
});

test("HTTP transcription and failed streaming probes never select raw PCM", () => {
  for (const backend of [undefined, "remote:stt", "faster-whisper:small", "unknown"]) {
    assert.equal(resolveRecordedInput(gateway, backend), "transcribe");
  }
  assert.equal(resolveRecordedInput({ ...gateway, stt_base_url: "http://localhost:8178" }, "off"), "transcribe");
  // No URL means no authorized destination for the key. Never reuse a hidden direct endpoint.
  assert.equal(resolveRecordedInput({ ...gateway, has_stt_api_key: true }, "off"), "unavailable");
});

test("a legacy STT probe only allows raw audio on explicit realtime profiles with STT off", () => {
  for (const gateway_profile of ["auto", "step", "balanced"]) {
    assert.equal(resolveRecordedInput({ ...gateway, gateway_profile }, "off"), "unavailable");
  }
  for (const gateway_profile of ["realtime", "local-realtime"]) {
    assert.equal(resolveRecordedInput({ ...gateway, gateway_profile }, "off"), "native");
  }
  assert.equal(resolveRecordedInput(null, "off"), "unavailable");
});

test("the ASR probe chooses at most one pipeline, including a late ready event", () => {
  let socket;
  const original = { window: globalThis.window, WebSocket: globalThis.WebSocket };
  globalThis.window = globalThis;
  globalThis.WebSocket = class {
    constructor(url) { this.url = String(url); socket = this; }
    close() {}
  };
  try {
    const client = new DaemonClient("http://localhost", "ws://localhost/ws", {});
    const choices = [];
    const start = () => client.openStreamingAudio({
      onReady: () => choices.push("stream"),
      onUnavailable: (_, backend) => choices.push(resolveRecordedInput(gateway, backend)),
    });
    const send = (type, backend) => socket.onmessage({ data: JSON.stringify({ type, backend }) });
    start();
    send("unavailable", "off");
    send("ready");
    start();
    send("error", "off");
    start();
    send("ready");
    send("unavailable", "off");
    assert.deepEqual(choices, ["native", "transcribe", "stream"]);
    const handle = client.openStreamingAudio({
      onFinal: text => choices.push(text), onClose: () => choices.push("closed"),
    }, 42);
    assert.equal(new URL(socket.url).searchParams.get("revision"), "42");
    send("ready");
    send("error");
    send("final");
    socket.onclose();
    handle.close();
    assert.deepEqual(choices, ["native", "transcribe", "stream", "closed"]);
    const incompatible = client.openStreamingAudio({
      onReady: () => assert.fail("Started a microphone on the wrong sample rate"),
      onUnavailable: reason => choices.push(reason),
    });
    socket.onmessage({ data: JSON.stringify({ type: "ready", sample_rate: 24000 }) });
    send("ready");
    incompatible.close();
    assert.equal(choices.at(-1), "incompatible_sample_rate");
  } finally {
    Object.assign(globalThis, original);
  }
});

test("continuous speech round trips without sending inactive secrets or switching to file recognition", () => {
  const base = changeProfile(connectionDraft(saved), "continuous");
  assert.equal(base.live.url, LOCAL_CONTINUOUS);
  assert.equal(base.voice, "off");
  for (const voice of ["off", "stream", "gateway", "native"]) {
    const draft = { ...base, voice, sttUrl: LOCAL_ASR, sttKey: "speech-only", apiKey: "direct-only" };
    const patch = settingsPatch(draft, saved);
    assert.equal(patch.voice_input, voice);
    assert.equal(patch.gateway_profile, "continuous");
    assert.equal(patch.stt_api_key, voice === "stream" ? "speech-only" : undefined);
    assert.equal(patch.api_key, undefined);
    assert.equal(patch.stt_model, undefined);
    const reloaded = { ...saved, ...patch };
    const next = connectionDraft(reloaded);
    assert.equal(draftVoice(next, reloaded), voice);
    assert.equal(next.live.url, LOCAL_CONTINUOUS);
    assert.equal(next.sttKey, "");
    assert.equal(voiceInput(reloaded), ["stream", "gateway"].includes(voice) ? "probe" : voice);
    if (["stream", "gateway"].includes(voice)) {
      for (const backend of ["off", "whisper", undefined]) {
        assert.equal(resolveRecordedInput(reloaded, backend), "unavailable");
      }
    }
  }
  for (const profile of [null, "step"]) {
    const draft = { ...changeProfile(base, profile), voice: "stream", sttUrl: LOCAL_ASR };
    const patch = settingsPatch(draft, saved);
    assert.equal(voiceInput({ ...saved, ...patch }), "probe");
    assert.equal(resolveRecordedInput({ ...saved, ...patch }, "off"), "unavailable");
    assert.throws(() => settingsPatch({ ...draft, voice: "native" }, saved));
  }
});

test("flush waits for a final, close suppresses stale transcripts, and backpressure retires input", async () => {
  let socket;
  const original = { window: globalThis.window, WebSocket: globalThis.WebSocket };
  globalThis.window = globalThis;
  globalThis.WebSocket = class {
    static OPEN = 1;
    readyState = 1;
    bufferedAmount = 0;
    constructor() { socket = this; }
    send(data) { this.data = data; }
    close() { this.readyState = 3; }
  };
  try {
    const client = new DaemonClient("http://localhost", "ws://localhost/ws", {});
    const finals = [];
    const send = (type, text) => socket.onmessage({ data: JSON.stringify({ type, text }) });
    const stream = client.openStreamingAudio({ onFinal: text => finals.push(text) });
    send("ready");
    const flushed = stream.flush();
    assert.equal(JSON.parse(socket.data).type, "flush");
    send("final", "one");
    send("flushed");
    assert.ok(await flushed);
    stream.close();
    send("final", "late");
    assert.deepEqual(finals, ["one"]);
    const overrun = client.openStreamingAudio({ onClose: () => finals.push("closed") });
    send("ready");
    socket.bufferedAmount = 32000;
    overrun.sendPcm(new ArrayBuffer(20));
    assert.deepEqual(finals, ["one", "closed"]);
    assert.equal(overrun.isOpen(), false);
    client.ws = new WebSocket();
    assert.ok(client.sendAudioChunk(new ArrayBuffer(1280)));
    socket.bufferedAmount = 32000;
    assert.equal(client.sendAudioChunk(new ArrayBuffer(1280)), false);
  } finally {
    Object.assign(globalThis, original);
  }
});

test("native audio starts before pre-roll, ends on media time and never exports a second command", async () => {
  const navigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const audio = globalThis.AudioContext;
  let processor, ended, rate = 48000;
  const track = { stop() {}, addEventListener(name, fn) { if (name === "ended") ended = fn; } };
  const node = () => ({ gain: {}, connect() {}, disconnect() {} });
  Object.defineProperty(globalThis, "navigator", { configurable: true,
    value: { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [track] }) } } });
  globalThis.AudioContext = class {
    sampleRate = rate;
    createMediaStreamSource = node;
    createGain = node;
    createScriptProcessor() { return processor = node(); }
    async close() {}
  };
  try {
    const events = [];
    const pipeline = new VoiceAudioPipeline({
      onSpeechStart: () => events.push("begin"), onPcmChunk: () => events.push("pcm"),
      onSpeechEnd: () => events.push("end"), onUtterance: () => events.push("wav"),
      onError: () => events.push("error"),
    });
    const feed = (value, n) => {
      for (let i = 0; i < n; i++) {
        processor.onaudioprocess({ inputBuffer: { getChannelData: () => new Float32Array(2048).fill(value) } });
      }
    };
    await pipeline.start({ continuous: true });
    feed(0, 4);
    feed(0.5, 2);
    assert.deepEqual(events, []);
    feed(0.5, 1);
    assert.deepEqual(events, ["begin", ...Array(7).fill("pcm")]);
    feed(0, 13);
    assert.equal(events.at(-1), "end");
    assert.equal(events.filter(e => e === "end").length, 1);
    assert(!events.includes("wav"));
    ended();
    assert.equal(events.at(-1), "error");
    assert(!pipeline.active);
    feed(0.5, 4);
    assert.equal(events.at(-1), "error");
    events.length = 0;
    await pipeline.start({ continuous: true });
    feed(0.5, 360);
    assert(!events.includes("end"));
    assert.equal(events.at(-1), "error");
    assert(!pipeline.active);
    events.length = 0;
    await pipeline.start({ streamOnly: true });
    feed(0.5, 4);
    feed(0, 13);
    assert.equal(events.filter(e => e === "pcm").length, 17);
    assert.equal(events.filter(e => e === "begin").length, 1);
    assert(!events.includes("end") && !events.includes("wav"));
    pipeline.stop();
    for (rate of [44100, 48000]) {
      const samples = new Float32Array(2048 * 75).map((_, i) => Math.sin(i * 0.125));
      const resample = async blockSize => {
        const buffers = [];
        const stream = new VoiceAudioPipeline({ onPcmChunk: b => buffers.push(Buffer.from(b)) });
        await stream.start({ streamOnly: true });
        for (let i = 0; i < samples.length; i += blockSize) {
          const data = samples.subarray(i, i + blockSize);
          processor.onaudioprocess({ inputBuffer: { getChannelData: () => data } });
        }
        stream.stop();
        return Buffer.concat(buffers);
      };
      const actual = await resample(2048);
      assert.equal(actual.length / 2, Math.floor((samples.length - 1) * 16000 / rate) + 1);
      assert.deepEqual(actual, await resample(samples.length));
    }
  } finally {
    if (navigator) Object.defineProperty(globalThis, "navigator", navigator);
    else delete globalThis.navigator;
    globalThis.AudioContext = audio;
  }
});
