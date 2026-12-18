import React, { useEffect, useRef, useState } from "react";
import { HoloPanel } from "./HoloPanel";
import { LocalAsrPanel } from "./LocalAsrPanel";
import { FlashDiagnostics } from "./FlashDiagnostics";
import {
  activeGateway, architectureFor, canShareControls, changeProfile, CONNECTION_PRESETS, connectionDraft,
  draftVoice, editConnection, localAsrError, settingsPatch, speechEndpoint, usesLocalAsr, type ConnectionDraft,
} from "../shared/connection";
import type { ClientSettings, GatewayTestResult, ProviderTestResult } from "../shared/types";
import { ApiFields, Destinations, GatewayFields, Toggle, VoiceFields, type Editor, type Protocols } from "./ConnectionForm";

const DEFAULT_HTTP = "http://127.0.0.1:9998";
const routes = ["step", "auto", "realtime", "local-realtime", "low-latency", "balanced", "high-accuracy"];

function WindowsControls({ saved, draft: d, update }: Editor) {
  const uia = saved.windows_uia;
  if (!uia) return null;
  if (uia.status === "unavailable") {
    return <p>Windows 控件接口不可用。请在客户端 Python 环境安装 comtypes 并重启。</p>;
  }
  const supported = d.profile === null ? d.provider !== "mock"
    : d.profile === "step" || d.profile === "continuous" ||
      (d.profile === saved.gateway_profile && saved.connection?.mode === "step");
  return <>
    {typeof saved.share_controls === "boolean" && (canShareControls(d, saved) ? <>
      <Toggle label="向动作模型共享控件摘要" checked={d.shareControls}
        change={shareControls => update({ shareControls })} />
      <p>每次请求动作时，最多随截图发送 48 个前台控件的类型、名称和中心坐标。名称可能含隐私信息。切换连接后需重新开启。</p>
    </> : supported ? <p>请先保存新连接，再为该连接开启控件摘要共享。</p>
      : <p>控件摘要共享支持 API 直连、分步网关和持续推流。</p>)}
    {(d.anchor || d.shareControls) && <p>{uia.status === "idle" ? "下一轮将读取前台窗口的控件。" :
      `上次读取了 ${uia.count} 个控件（${uia.status}）。`}完整控件树和输入值仅在本机使用。</p>}
    {d.anchor && (d.profile === null || d.profile === "step" || d.profile === "continuous") &&
      (d.profile === "continuous" ? <p>持续推流通过鼠标单击。通过控件执行单击需选择按轮推理。</p>
      : d.policy === "guide" ? <p>只读指导仅标注位置。要配置控件单击，请先选择允许操作的执行策略。</p>
      : <>
        <Toggle label="允许通过 Windows 控件执行已核验的单击" checked={d.nativeControls}
          change={nativeControls => update({ nativeControls })} />
        <p>支持按钮、复选框和可选项。关闭时仍会校准鼠标位置。原生操作结果不确定时停止。</p>
        <p>单次输入时会检查编辑器焦点。支持的控件可在本机核对新插入的文字。关闭控件辅助可停用此读取。</p>
      </>)}
  </>;
}

function ExecutionFields({ saved, draft: d, update }: Editor) {
  const speechText = d.profile === "continuous" && ["stream", "gateway"].includes(draftVoice(d, saved));
  const shortcutLabel = architectureFor(d.profile) === "A" ? "L0 本地快捷指令"
    : speechText ? "L0 本地快捷指令 · 键盘和最终转写" : "L0 本地快捷指令 · 仅键盘";
  return (
    <section>
      <h3>观察与执行</h3>
      <label className="field">
        执行策略
        <select value={d.policy} onChange={e => update({ policy: e.target.value as ClientSettings["policy"] })}>
          <option value="guide">只读指导 · 仅标注</option>
          <option value="strict">严格 · 更多操作需确认</option>
          <option value="balanced">平衡 · 敏感操作需确认</option>
          <option value="permissive">宽松 · 保留必要检查</option>
        </select>
      </label>
      <Toggle label="纯视觉，只使用屏幕画面" checked={d.visionOnly} change={visionOnly => update({ visionOnly })} />
      {d.visionOnly ? <p>纯视觉已停用 L0 快捷指令和控件辅助。关闭「纯视觉」后可分别设置。</p> : <>
        <Toggle label="在本机用控件辅助定位和核验" checked={d.anchor} change={anchor => update({ anchor })} />
        <WindowsControls saved={saved} draft={d} update={update} />
        <Toggle label={shortcutLabel} checked={d.localFast} change={localFast => update({ localFast })} />
        <p>单独说「打开浏览器」可走 L0。指定任务栏图标或要求继续搜索时交给模型。快捷指令同样经过安全检查。</p>
      </>}
      {d.profile === "continuous" && <>
        <Toggle label="推理时附带上一步画面" checked={d.previousFrame} change={previousFrame => update({ previousFrame })} />
        <p>关闭后仍持续推流，每次只用当前画面定位。附带上一步画面需要模型支持，可能增加延迟。</p>
      </>}
      <Toggle label="用户移动鼠标时暂停" checked={d.takeover} change={takeover => update({ takeover })} />
      <Toggle label="自动标注动作位置" checked={d.overlay} change={overlay => update({ overlay })} />
      <details>
        <summary>高级设置</summary>
        <div className="stack">
          <label className="field">
            任务最大步数
            <input type="number" min="1" max="200" value={d.maxSteps} onChange={e => update({ maxSteps: e.target.value })} />
          </label>
          <Toggle label="流式解析完整动作" checked={d.stream} change={stream => update({ stream })} />
          {(d.profile !== null || d.provider !== "codex") && <>
            <Toggle label="允许额外的模型安全复核" checked={d.monitor} change={monitor => update({ monitor })} />
            {d.monitor && <p>仅在配置了可用的复核模型时发送任务和动作摘要。本地规则始终生效。</p>}
          </>}
          <Toggle label="保护前台窗口焦点" checked={d.focus} change={focus => update({ focus })} />
          {d.focus && <label className="field">
            额外保护窗口关键词
            <input value={d.protectedWindows} placeholder="用英文逗号分隔"
              onChange={e => update({ protectedWindows: e.target.value })} />
          </label>}
          <Toggle label="在本机录制操作轨迹和截图" checked={d.record} change={record => update({ record })} />
          {d.record && <p>录制可能包含敏感信息，请在任务结束后检查保存内容。</p>}
        </div>
      </details>
    </section>
  );
}

type Notice = { ok: boolean; text: string };

function SettingsEditor({ http, initial, protocols }: { http: string; initial: ClientSettings; protocols: Protocols }) {
  const [saved, setSaved] = useState(initial);
  const [draft, setDraft] = useState(() => connectionDraft(initial));
  const previousA = useRef(architectureFor(draft.profile) === "B" ? null : draft.profile);
  const previousB = useRef(architectureFor(draft.profile) === "B" ? draft.profile : "continuous");
  const [busy, setBusy] = useState<"test" | "voice" | "save" | null>(null);
  const [test, setTest] = useState<Notice | null>(null);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [models, setModels] = useState<string[]>([]);
  const [dirty, setDirty] = useState(false);
  const live = architectureFor(draft.profile) === "B";
  const direct = draft.profile === null;
  const legacy = !live && !direct && draft.profile !== "step";
  const voice = draftVoice(draft, saved);
  const [speechTest, setSpeechTest] = useState<Notice | null>(null);

  function clearTest() {
    setModels([]);
    setTest(null);
    setSpeechTest(null);
  }

  function update(fields: Partial<ConnectionDraft>) {
    if ("voice" in fields || "sttKey" in fields || "sttUrl" in fields) {
      setSpeechTest(null);
      if (live) setTest(null);
    }
    if ("provider" in fields || "baseUrl" in fields || "apiKey" in fields || "gateway" in fields || "live" in fields) {
      clearTest();
    }
    setDirty(true);
    setNotice(null);
    setDraft(d => editConnection(d, fields, saved));
  }

  function choose(profile: string | null) {
    if (draft.profile === profile) return;
    if (!live) previousA.current = draft.profile;
    else previousB.current = draft.profile;
    update(changeProfile(draft, profile));
  }

  function reset(s: ClientSettings) {
    setSaved(s);
    const next = connectionDraft(s);
    setDraft(next);
    if (architectureFor(next.profile) === "A") previousA.current = next.profile;
    else previousB.current = next.profile;
    setDirty(false);
    setNotice(null);
    clearTest();
  }

  const editor: Editor = { saved, draft, update };

  async function probeSpeech() {
    if (busy) return;
    const gw = activeGateway(draft);
    const independent = voice === "stream";
    if (!(independent ? draft.sttUrl : gw.url).trim()) {
      setSpeechTest({ ok: false, text: "请先填写服务地址。" });
      return;
    }
    setBusy("voice");
    setSpeechTest(null);
    try {
      const destination = independent
        ? speechEndpoint(draft, saved)
        : { gateway_url: gw.url.trim(), gateway_token: gw.token.trim() || undefined };
      const res = await fetch(`${http}/api/audio/stream/test`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ voice_input: voice, ...destination }),
      });
      const result = await res.json();
      if (!res.ok || !result.ok) {
        throw new Error(result.reason ? localAsrError(result.reason) : result.error || "流式转写不可用。");
      }
      const temporary = usesLocalAsr(draft, saved) && !saved.local_asr?.enabled;
      setSpeechTest({ ok: true, text: `${result.backend} · ${temporary ? "临时测试通过，保存后生效。" : "转写测试通过。"}未发送音频。` });
    } catch (error) {
      setSpeechTest({ ok: false, text: error instanceof Error ? error.message : "连接失败。" });
    } finally {
      setBusy(null);
    }
  }

  async function probe() {
    if (busy || (direct && draft.provider === "codex")) return;
    const gw = activeGateway(draft);
    if (!(direct ? draft.baseUrl : gw.url).trim()) {
      setTest({ ok: false, text: "请先填写服务地址。" });
      return;
    }
    setBusy("test");
    clearTest();
    try {
      const body = direct
        ? { provider: draft.provider, base_url: draft.baseUrl.trim(), api_key: draft.apiKey.trim() || undefined }
        : { gateway_url: gw.url.trim(), gateway_token: gw.token.trim() || undefined,
            gateway_profile: draft.profile, voice_input: voice };
      const res = await fetch(`${http}/api/${direct ? "provider" : "gateway"}/test`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      const result = await res.json() as ProviderTestResult | GatewayTestResult;
      if (!res.ok || !result.ok) throw new Error(result.error || "服务不可用，请检查地址和密钥。");
      if ("modes" in result) {
        const required = live ? "realtime" : "step";
        if (!legacy && result.modes?.length && !result.modes.includes(required)) {
          throw new Error(`网关已连接，但未声明 ${required} 模式。`);
        }
        if (draft.profile === "continuous") {
          if (result.capabilities?.continuous !== "continuous.v1" || !result.capabilities.live_vision ||
              (voice === "native" && !result.capabilities.incremental_audio)) {
            throw new Error("网关未确认持续画面或所选音频能力。请检查服务版本和模型。");
          }
          setTest({ ok: true, text: `已协商持续画面${voice === "native" ? "和原生语音" : ""} · ${result.latency_ms} ms。未发送画面或语音。` });
        } else {
          setTest({ ok: true, text: `握手成功 · ${result.latency_ms} ms。需另行验证模型能力。` });
        }
      } else {
        setModels(result.models || []);
        setTest({ ok: true, text: `连接成功 · ${result.latency_ms} ms · ${result.models?.length || 0} 个模型` });
      }
    } catch (err) {
      setTest({ ok: false, text: err instanceof Error ? err.message : "连接失败。" });
    } finally {
      setBusy(null);
    }
  }

  async function save() {
    if (busy) return;
    setBusy("save");
    setNotice(null);
    try {
      const patch = settingsPatch(draft, saved);
      const res = await fetch(`${http}/api/settings`, {
        method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(patch),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "保存失败。");
      reset(data);
      setNotice({ ok: true, text: data.persist_settings === false ? "已应用，仅本次运行有效" : "设置已保存并生效" });
    } catch (err) {
      setNotice({ ok: false, text: err instanceof Error ? err.message : "无法连接本地服务。" });
    } finally {
      setBusy(null);
    }
  }

  return (
    <>
      <main className="content">
        <fieldset disabled={!!busy}>
          <div className="row section-title"><h2>推理架构</h2><span>切换后保存生效</span></div>
          <div className="architectures" role="group" aria-label="推理架构">
            <button type="button" aria-pressed={!live} onClick={() => { if (live) choose(previousA.current); }}>
              <span className="letter">A</span>
              <span><strong>按轮推理</strong><small>文字或语音指令，按步看图</small></span>
              <i />
            </button>
            <button type="button" aria-pressed={live} onClick={() => { if (!live) choose(previousB.current); }}>
              <span className="letter">B</span>
              <span><strong>持续会话 <em>实验</em></strong><small>持续画面 · 原生语音或转写</small></span>
              <i />
            </button>
          </div>

          <div className="columns">
            <div className="stack">
              <section>
                <div className="row"><h3>{live ? "会话预设" : "连接预设"}</h3>
                  {legacy && <span className="badge">兼容 · {draft.profile}</span>}
                </div>
                <div className="segments" role="group" aria-label="连接预设">
                  {CONNECTION_PRESETS.filter(p => p.architecture === (live ? "B" : "A")).map(p =>
                    <button type="button" key={p.name} aria-pressed={p.profile === draft.profile || (legacy && p.profile === "step")}
                      onClick={() => choose(p.profile)}>{p.name}</button>)}
                </div>
                {direct ? <ApiFields {...editor} protocols={protocols} models={models} /> : <GatewayFields {...editor} />}
                {direct && draft.output === "flash" && saved.openai_json_format === "flash" &&
                  !saved.openai_tool_calling && !saved.gateway_url && !dirty &&
                  <FlashDiagnostics http={http} revision={saved.connection_revision} />}
                {!direct && !live && <details key={draft.profile} open={legacy}>
                  <summary>网关路由 · {draft.profile}</summary>
                  <label className="field">
                    兼容已有部署
                    <select value={draft.profile || "auto"} onChange={e => choose(e.target.value)}>
                      {[...new Set([...routes, draft.profile || "auto"])].map(id =>
                        <option key={id} value={id}>{id === "step" ? "step（按轮）" : id}</option>)}
                    </select>
                  </label>
                  {legacy && <p>保留旧版传输行为。选择分步网关可切换到标准 A 路径。</p>}
                </details>}
                {(!direct || (draft.provider && !["mock", "codex"].includes(draft.provider))) && (
                  <div className="test">
                    <button type="button" className="btn" onClick={probe}>
                      {busy === "test" ? "检测中…" : direct ? "测试连接并获取模型" : "测试网关连接"}
                    </button>
                    {test && <p role="status" className={test.ok ? "ok" : "error"}>{test.text}</p>}
                  </div>
                )}
              </section>
              <section>
                <h3>{draft.profile === "native-realtime" ? "原生语音" : "输入与播报"}</h3>
                <VoiceFields {...editor} />
                {usesLocalAsr(draft, saved) && <LocalAsrPanel key={saved.connection_revision}
                  http={http} saved={saved} onDownload={() => setSpeechTest(null)} />}
                {(voice === "stream" || voice === "gateway") &&
                  <div className="test">
                    <button type="button" className="btn" onClick={probeSpeech}>
                      {busy === "voice" ? "检测中…" : "测试流式转写"}
                    </button>
                    {speechTest && <p role="status" className={speechTest.ok ? "ok" : "error"}>{speechTest.text}</p>}
                  </div>}
              </section>
            </div>
            <div className="stack">
              <Destinations {...editor} />
              {saved.holo_supported && !(direct && draft.provider === "codex") &&
                <HoloPanel key={saved.connection_revision} http={http} dirty={dirty} {...editor} />}
              <ExecutionFields {...editor} />
              <div className="key-hint"><kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>X</kbd> 紧急停止</div>
            </div>
          </div>
        </fieldset>
      </main>
      <footer>
        <span role="status" className={notice ? (notice.ok ? "ok" : "error") : ""}>
          {notice?.text || (dirty ? "有未保存的更改" : saved.persist_settings === false ? "仅本次运行有效" : "密钥保存在本机配置中")}
        </span>
        {dirty && <button className="btn subtle" type="button" disabled={!!busy} onClick={() => reset(saved)}>撤销更改</button>}
        <button className="btn primary" type="button" onClick={save} disabled={!!busy}>
          {busy === "save" ? "保存中…" : "保存并生效"}
        </button>
      </footer>
    </>
  );
}

export function SettingsApp() {
  const [shared, setShared] = useState(false);
  const [initial, setInitial] = useState<{ http: string; settings: ClientSettings; protocols: Protocols } | null>(null);
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    async function load() {
      try {
        const cfg = await window.skydiveShell?.getConfig();
        if (!signal.aborted) setShared(Boolean(cfg?.shareSettings));
        const http = (cfg?.daemonHttp || DEFAULT_HTTP).replace(/\/$/, "");
        const [settings, protocols] = await Promise.all(["settings", "providers"].map(async resource => {
          const res = await fetch(`${http}/api/${resource}`, { signal });
          if (!res.ok) throw new Error(res.statusText);
          return res.json();
        }));
        if (!signal.aborted) setInitial({ http, settings, protocols });
      } catch {
        if (!signal.aborted) setError(true);
      }
    }
    void load();
    return () => controller.abort();
  }, [attempt]);

  return (
    <div className="settings-shell">
      <header>
        <span className="orb" /><strong>OpenSkydive</strong><span>设置</span>
        {shared && <span title="远控和录屏可以看到此窗口中的配置">共享可见</span>}
        {window.skydiveShell && <button type="button" className="link" onClick={() => window.skydiveShell?.openInspector()}>Web 调试台 ↗</button>}
        <div className="window-controls">
          <button type="button" title="最小化" onClick={() => window.skydiveShell?.minimizeSettings()}>—</button>
          <button type="button" title="关闭设置窗口" onClick={() => window.skydiveShell?.closeSettings()}>✕</button>
        </div>
      </header>
      {initial ? <SettingsEditor http={initial.http} initial={initial.settings} protocols={initial.protocols} /> :
        <main className="loading">{error ? <>
          <p>无法读取本机配置。请检查客户端服务。</p>
          <button className="btn" type="button" onClick={() => { setError(false); setAttempt(n => n + 1); }}>重新加载</button>
        </> : "正在读取设置…"}</main>}
    </div>
  );
}
