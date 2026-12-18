import React from "react";
import {
  activeGateway, architectureFor, canShareControls, draftVoice, isFlashEndpoint, LOCAL_ASR, LOCAL_CONTINUOUS, LOCAL_GATEWAY,
  savedSpeechKey, supportsSharedStt, usesLocalAsr, voiceChoices,
  type ConnectionDraft,
} from "../shared/connection";
import type { ClientSettings, VoiceInput, VoiceRoute } from "../shared/types";

export type Protocols = Record<string, { label: string; base_url: string; model: string }>;
export type Editor = {
  saved: ClientSettings;
  draft: ConnectionDraft;
  update: (changes: Partial<ConnectionDraft>) => void;
};

const endpoints = [
  { name: "OpenAI", url: "https://api.openai.com/v1", model: "gpt-4.1" },
  { name: "OpenRouter", url: "https://openrouter.ai/api/v1", model: "openai/gpt-4.1" },
  { name: "阿里云百炼", url: "https://dashscope.aliyuncs.com/compatible-mode/v1", model: "qwen-vl-max" },
  { name: "Gemini 兼容", url: "https://generativelanguage.googleapis.com/v1beta/openai", model: "gemini-2.5-flash" },
  { name: "Ollama 本机", url: "http://127.0.0.1:11434/v1", model: "qwen2.5vl:7b" },
];

const voiceLabels: Record<VoiceRoute, string> = {
  off: "只用键盘",
  shared: "使用视觉 API 的转写接口",
  whisper: "独立 Whisper 兼容服务",
  stream: "独立流式 ASR · OpenSkydive",
  gateway: "网关 ASR",
  clip: "整段音频给 Omni（实验）",
  native: "原生音频",
  unavailable: "请重新选择语音输入",
};

export function Toggle({ label, checked, change }: {
  label: string; checked: boolean; change: (value: boolean) => void;
}) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={checked} onChange={e => change(e.target.checked)} />
      <span>{label}</span>
    </label>
  );
}

function Secret({ label, value, saved, change }: {
  label: string; value: string; saved: boolean; change: (value: string) => void;
}) {
  return (
    <label className="field">
      <span>{label}{saved && <small>已保存</small>}</span>
      <input type="password" autoComplete="new-password" value={value} onChange={e => change(e.target.value)}
        placeholder={saved ? "留空保留原密钥" : "无需鉴权可留空"} />
    </label>
  );
}

export function ApiFields({ saved, draft: d, update, protocols, models }: Editor & {
  protocols: Protocols; models: string[];
}) {
  const select = (provider: string, endpoint?: typeof endpoints[number]) => {
    const prior = provider === saved.provider ? saved : undefined;
    const spec = protocols[provider];
    update({
      provider, apiKey: "",
      baseUrl: endpoint?.url || prior?.effective_base_url || spec?.base_url || "",
      model: provider === "codex" ? prior?.model || "" : endpoint?.model || prior?.effective_model || spec?.model || "",
      codexFast: provider === "codex" && prior?.codex_fast === true,
      voice: !supportsSharedStt(provider) && d.voice === "shared" ? "off" : d.voice,
      tier: prior && !endpoint ? prior.tier_mode || "auto" : "L3",
    });
  };
  const same = d.provider === saved.provider && d.baseUrl.trim().replace(/\/+$/, "") === saved.effective_base_url;
  return (
    <>
      <label className="field">
        接口协议
        <select value={d.provider} onChange={e => select(e.target.value)}>
          {saved.gateway_url && <option value="">恢复上次直连设置</option>}
          {Object.entries(protocols).map(([id, p]) => <option key={id} value={id}>{p.label}</option>)}
        </select>
      </label>
      {!d.provider ? <p>网关模式隐藏了上次的直连地址。选择接口协议即可在这里重新配置。</p>
        : d.provider === "codex" ? <>
          <p>实验功能。使用本机 Codex CLI 的登录账号，截图和指令会发往 OpenAI。可用 codex login status 检查登录状态。</p>
          <label className="field">
            模型 ID（可选）
            <input value={d.model} spellCheck={false} onChange={e => update({ model: e.target.value })}
              placeholder={d.codexFast ? "gpt-6.3-astra" : "使用 Codex 默认模型"} />
          </label>
          <Toggle label="请求 Fast 优先服务" checked={d.codexFast} change={codexFast => update({ codexFast })} />
          <p>Fast 可能增加用量。账号或模型不支持时会停止请求。语音需单独选择转写服务。</p>
        </> : d.provider === "mock" ? <p>仅在虚拟桌面运行脚本演示，无需密钥。</p> : <>
          {d.provider === "openai" && <div className="shortcuts">
            {endpoints.map(item => <button key={item.name} type="button" onClick={() => select("openai", item)}>
              {item.name}
            </button>)}
          </div>}
          <label className="field">
            API 地址
            <input type="text" spellCheck={false} value={d.baseUrl} placeholder={protocols[d.provider]?.base_url}
              onChange={e => update({ baseUrl: e.target.value, apiKey: "", tier: "L3" })} />
          </label>
          <div className="fields">
            <label className="field">
              视觉模型
              <input list="model-list" value={d.model} onChange={e => update({ model: e.target.value })} placeholder="支持截图输入的模型 ID" />
              <datalist id="model-list">{models.map(model => <option key={model} value={model} />)}</datalist>
            </label>
            <Secret label="API Key" value={d.apiKey} saved={same && saved.has_api_key} change={apiKey => update({ apiKey })} />
          </div>
          {isFlashEndpoint(d) && d.output !== "flash" && <div className="shortcuts">
            <button type="button" onClick={() => update({ model: "deepseek-flash", output: "flash" })}>
              {d.model.trim() === "deepseek-flash" ? "启用 Flash 电脑操作（实验）" : "改用 deepseek-flash · 电脑操作（实验）"}
            </button>
          </div>}
          {["openai", "deepseek"].includes(d.provider) && <label className="field">
            动作输出
            <select value={d.output} onChange={e => update({ output: e.target.value })}>
              <option value="tools">优先工具调用 · 归一化 0–1000</option>
              <option value="normalized">JSON · 归一化 0–1000</option>
              {isFlashEndpoint(d) && d.model.trim() === "deepseek-flash" &&
                <option value="flash">Flash 电脑操作 · 实验</option>}
              <option value="pixel">JSON · 截图像素</option>
              <option value="norm1000">JSON Schema · 归一化 0–999</option>
            </select>
            {d.output === "tools" && isFlashEndpoint(d) && d.model.trim() === "deepseek-flash" &&
              <small>当前使用标准工具调用。选择「Flash 电脑操作」可启用按需裁剪和选择性精定位。</small>}
            {d.output === "norm1000" && <small>每轮一个动作。服务需支持 JSON Schema，失败时停止。</small>}
            {d.output === "normalized" && <small>每轮一个动作。需要支持 JSON Object 的视觉模型，可用于 DeepSeek Flash。</small>}
          </label>}
          {d.output === "flash" && isFlashEndpoint(d) && <label className="field">
            Flash 思考
            <select value={d.flashThinking} onChange={e => update({ flashThinking: e.target.value as ConnectionDraft["flashThinking"] })}>
              <option value="auto">自动 · 难题或结果异常时轻量思考</option>
              <option value="off">关闭 · 优先响应速度</option>
              <option value="low">每步轻量思考</option>
            </select>
            <small>仅直连上方视觉 API，每次请求一个动作。按任务选择整屏、窗口或局部截图。思考可能增加用时和费用。</small>
            {!d.visionOnly && saved.windows_uia && <small>若要使用控件编号，请先保存连接，再开启控件辅助和控件摘要共享。</small>}
          </label>}
          {["openai", "deepseek"].includes(d.provider) && !["pixel", "flash"].includes(d.output) && <>
            <Toggle label="高清单点标注" checked={d.hdPoints} change={hdPoints => update({ hdPoints })} />
            <small>仅限真实桌面的单目标标注。向上方视觉 API 发送最高 1920 像素宽的当前截图，可能增加耗时和费用。</small>
          </>}
          {saved.l2_base_url && d.output !== "flash" && <label className="field">
            已有分层配置
            <select value={d.tier} onChange={e => update({ tier: e.target.value })}>
              <option value="L3">仅使用上方视觉 API</option>
              <option value="L1">仅使用已配置的本地 L2 执行动作</option>
              {["auto", "L2"].map(id => <option key={id} value={id}>兼容 {id} · 允许回退到主视觉 API</option>)}
            </select>
            <small>L2 · {saved.l2_base_url}</small>
            {saved.skip_duplicate_l2 && d.tier === "auto" &&
              <small>已保存的 L2 与视觉 API 地址和模型相同，且没有独立密钥。自动模式跳过重复请求。</small>}
          </label>}
        </>}
    </>
  );
}

export function GatewayFields({ saved, draft, update }: Editor) {
  const live = architectureFor(draft.profile) === "B";
  const gw = activeGateway(draft);
  const change = (url: string, token: string) => update(live ? { live: { url, token } } : { gateway: { url, token } });
  return (
    <>
      <div className="field">
        <div className="row"><label htmlFor="gw-url">{draft.profile === "continuous" ? "推理网关地址" : live ? "Realtime 网关地址" : "网关地址"}</label>
          <button className="link" type="button" onClick={() => change(draft.profile === "continuous" ? LOCAL_CONTINUOUS : LOCAL_GATEWAY, "")}>使用本机</button></div>
        <input id="gw-url" value={gw.url} spellCheck={false} onChange={e => change(e.target.value, "")}
          placeholder={draft.profile === "continuous" ? LOCAL_CONTINUOUS : "127.0.0.1:8780 或 wss://team.example.com"} />
      </div>
      <Secret label="Gateway Token" value={gw.token} saved={gw.url.trim() === saved.gateway_url && saved.has_gateway_token}
        change={token => change(gw.url, token)} />
      <p>{draft.profile === "continuous" ? "开麦期间持续向此网关发送桌面画面，包括说话前和任务间。关闭麦克风或急停可结束推流。仅用键盘时只在任务期间发送。"
        : live ? "服务端需配置 OpenAI Realtime 或 Gemini Live。当前首段音频仍按任务启动，尚未验证句中推理。"
        : "填写 OpenSkydive 网关地址。模型、Compact 或 JSON 输出及缓存由网关配置。"}</p>
    </>
  );
}

export function VoiceFields({ draft: d, saved, update }: Editor) {
  const voice = draftVoice(d, saved);
  const transcribes = ["shared", "whisper", "gateway", "stream"].includes(voice);
  const streaming = voice === "stream" || (d.profile === "continuous" && voice === "gateway");
  const local = usesLocalAsr(d, saved);
  const legacy = d.voice === "auto" && ["local-realtime", "realtime"].includes(d.profile || "") && voice === "gateway";
  return (
    <>
      {d.profile !== "native-realtime" &&
        <div className="field">
          <div className="row">
            <label htmlFor="voice-input">语音输入</label>
            <button type="button" className="link"
              onClick={() => update({ voice: "stream", sttUrl: LOCAL_ASR, sttKey: "", clearSttKey: true })}>使用本机 ASR</button>
          </div>
          <select id="voice-input" value={voice} onChange={e => update({ voice: e.target.value as VoiceInput })}>
            {voice === "unavailable" && <option value="unavailable" disabled>{voiceLabels.unavailable}</option>}
            {voiceChoices(d.profile, d.provider).map(id => id !== "auto" &&
              <option value={id} key={id}>{voiceLabels[id]}</option>)}
          </select>
        </div>}
      {voice === "native" && <p>语音直接交给上方网关的模型，不经过转写。键盘指令仍可使用。</p>}
      {d.profile === "continuous" && voice === "native" &&
        <p>语音命令限 15 秒。真实桌面上每次输入都需确认，建议先用只读指导。</p>}
      {voice === "off" && <p>麦克风已停用，已有转写配置会保留。</p>}
      {voice === "clip" && <p>断句后上传整段录音，限 6 秒。需要支持音频的模型。任务中请用文字修正。</p>}
      {streaming && <p>语音仅发给选定的流式识别服务，定稿后把文字交给视觉模型。识别服务不可用时停止录音。</p>}
      {voice === "gateway" && !streaming && <p>{legacy ? "兼容模式下，网关明确关闭转写时使用原始音频。" :
        "优先使用网关流式识别，不支持流式时在同一网关按句转写。服务端决定识别模型。"}</p>}
      {voice === "shared" && <p>同一地址需支持音频转写。仅支持图片的模型服务可另选独立转写。</p>}
      {(voice === "whisper" || voice === "stream") && <>
        <div className="field">
          <label htmlFor="asr-url">独立转写地址</label>
          <input id="asr-url" value={d.sttUrl} spellCheck={false}
            placeholder={voice === "stream" ? LOCAL_ASR : "例如 http://127.0.0.1:8178/v1"}
            onChange={e => update({ voice, sttUrl: e.target.value, sttKey: "" })} />
        </div>
        <Secret label="转写 API Key" value={d.sttKey} saved={savedSpeechKey(d, saved) && !(local && d.clearSttKey)}
          change={sttKey => update({ sttKey })} />
        {local && d.clearSttKey && savedSpeechKey(d, saved) && <p>使用本机 ASR 将在保存后清除此地址的转写密钥。</p>}
        {voice === "stream" && !local && d.sttUrl.trim().replace(/\/+$/, "") === LOCAL_ASR &&
          <p>已设置密钥，仅连接已有服务。选择「使用本机 ASR」可清除密钥并启用自动启动。</p>}
      </>}
      {transcribes && <>
        {!streaming && <div className={voice === "gateway" ? "" : "fields"}>
          {voice !== "gateway" && <label className="field">
            转写模型
            <input list="stt-list" value={d.sttModel} onChange={e => update({ sttModel: e.target.value })} />
            <datalist id="stt-list">{["whisper-1", "gpt-transcribe", "gpt-4o-mini-transcribe", "whisper-large-v3-turbo", "FunAudioLLM/SenseVoiceSmall"]
              .map(model => <option key={model} value={model} />)}</datalist>
          </label>}
          <label className="field">
            识别语言
            <select value={d.language} onChange={e => update({ language: e.target.value })}>
              <option value="">自动识别</option><option value="zh">中文</option>
              <option value="en">English</option><option value="ja">日本語</option>
              {d.language && !["zh", "en", "ja"].includes(d.language) && <option value={d.language}>{d.language}</option>}
            </select>
          </label>
        </div>}
        <Toggle label="转写定稿后自动发送" checked={d.autoSend} change={autoSend => update({ autoSend })} />
      </>}
      <Toggle label="朗读提问和任务结果" checked={d.tts} change={tts => update({ tts })} />
    </>
  );
}

export function Destinations({ draft: d, saved }: Editor) {
  const voice = draftVoice(d, saved);
  const gw = activeGateway(d);
  const codex = d.profile === null && d.provider === "codex";
  const target = d.profile !== null ? (gw.url.trim() || "待填写网关地址")
    : codex ? "Codex CLI → OpenAI" : d.provider === "mock" ? "虚拟脚本" : d.baseUrl.trim() || "上次直连配置";
  const local = !codex && d.profile === null && d.provider !== "mock" && d.tier !== "L3" && saved.l2_base_url;
  const screenTarget = local ? d.tier === "L1" ? local : local + " 或 " + target : target;
  const monitor = d.profile === null ? (d.provider === "mock" ? "" : target) : saved.gateway_monitor_origin;
  const audioTarget = voice === "off" ? "已关闭" : voice === "whisper" || voice === "stream" ? d.sttUrl.trim() || "待填写转写地址"
    : voice === "shared" ? "同一视觉 API" : voice === "clip" ? "整段录音 → 网关" : voice === "native" ? "原始音频 → 网关"
    : voice === "gateway" ? "网关 ASR" : "尚未配置";
  return (
    <section className="destinations" aria-live="polite">
      <h3>数据去向</h3>
      <dl>
        <dt>截图与指令</dt><dd>{screenTarget}
          {d.output === "flash" && isFlashEndpoint(d) && (d.visionOnly ? " · 整屏" : " · 整屏或裁剪")}</dd>
        {saved.windows_uia && typeof saved.share_controls === "boolean" &&
          <><dt>控件摘要</dt><dd>{d.shareControls && canShareControls(d, saved) ? screenTarget : "不共享"}</dd></>}
        <dt>麦克风</dt><dd>{audioTarget}</dd>
        {!codex && d.holoEnabled && <><dt>定位截图</dt><dd>本机 Holo · 仅在需要精定位时</dd></>}
        {!codex && !d.holoEnabled && saved.grounder_base_url && saved.grounder_model &&
          !saved.grounder_base_url.startsWith("local://") && <>
            <dt>定位截图</dt><dd>{saved.grounder_base_url}</dd>
          </>}
        {d.monitor && monitor && (d.profile !== null || local) && <>
          <dt>文字复核</dt><dd>{monitor}</dd>
        </>}
      </dl>
      {d.profile !== null && <p>网关可能调用外部服务。请向部署者核对实际去向。</p>}
    </section>
  );
}
