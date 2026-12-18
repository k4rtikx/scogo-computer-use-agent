import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { cancelNarration, isLikelyVoiceNoiseWhenIdle, isVoiceStopCommand, speakNarration, VoiceAudioPipeline } from "../shared/audio";
import { localAsrError, resolveRecordedInput, voiceInput } from "../shared/connection";
import { holoFailure, holoSummary, useHoloWorker } from "../shared/holo";
import { DaemonClient, plannerSummary, type StreamingAudioHandle } from "../shared/client";
import type {
  ClientSettings,
  ConfirmAlternative,
  ConfirmRequest,
  DaemonStatus,
  OverlayEventMessage,
  TimelineItem,
} from "../shared/types";

const DEFAULT_HTTP = "http://127.0.0.1:9998";
const DEFAULT_WS = "ws://127.0.0.1:9998/ws";

const COLLAPSED_W = 92;
const COLLAPSED_H = 92;
const EXPANDED_W = 420;
const TARGET_OPTIONS: { id: ConfirmAlternative; label: string }[] = [
  { id: "reobserve", label: "重新观察" },
  { id: "point", label: "只标注" },
  { id: "clarify", label: "补充名称" },
];
const STATUS_TOAST_W = 300;
const STATUS_TOAST_H = 148;

function isLocalUrl(url: string): boolean {
  const low = (url || "").toLowerCase();
  return low.includes("127.0.0.1") || low.includes("localhost") || low.includes("::1");
}

function MicIcon({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="2" width="6" height="12" rx="3" />
      <path d="M5 10a7 7 0 0 0 14 0" />
      <line x1="12" y1="17" x2="12" y2="21" />
      <line x1="9" y1="21" x2="15" y2="21" />
    </svg>
  );
}

function SendIcon({ size = 15 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
      <line x1="22" y1="2" x2="11" y2="13" />
      <polygon points="22 2 15 22 11 13 2 9 22 2" />
    </svg>
  );
}

function OrbLogoIcon() {
  return (
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
      <path
        d="M12 3.2c4.4 0 8 3.2 8.7 7.4-.9-.8-2.2-1.3-3.7-1.3-2.1 0-3.8 1-5 2.4-1.2-1.4-2.9-2.4-5-2.4-1.5 0-2.8.5-3.7 1.3C4 6.4 7.6 3.2 12 3.2Z"
        fill="rgba(255,255,255,0.95)"
      />
      <path
        d="M12 11.7v6.6m0 0-2.6-2.4M12 18.3l2.6-2.4"
        stroke="rgba(255,255,255,0.95)"
        strokeWidth="2.1"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function HudApp() {
  const [connected, setConnected] = useState(false);
  const [pinned, setPinned] = useState(true);
  const [status, setStatus] = useState<DaemonStatus | null>(null);
  const [settings, setSettings] = useState<ClientSettings | null>(null);
  const [confirmReq, setConfirmReq] = useState<ConfirmRequest | null>(null);
  const [latestNotice, setLatestNotice] = useState<TimelineItem | null>(null);
  const [history, setHistory] = useState<TimelineItem[]>([]);
  const [showHistory, setShowHistory] = useState(false);

  const [expanded, setExpanded] = useState(true);
  const [shareHud, setShareHud] = useState(false);
  const [demo, setDemo] = useState(false);
  const [daemonHttp, setDaemonHttp] = useState("");
  const [input, setInput] = useState("");
  const [micOn, setMicOn] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [voiceHint, setVoiceHint] = useState("");
  const [toastText, setToastText] = useState("");
  const [dispatchError, setDispatchError] = useState("");
  const showHolo = connected && expanded && settings?.holo_supported && settings.provider !== "codex" &&
    settings.grounder_base_url?.replace(/\/+$/, "") === "local://holo";
  const [holo] = useHoloWorker(showHolo ? daemonHttp : undefined);

  const clientRef = useRef<DaemonClient | null>(null);
  const audioRef = useRef<VoiceAudioPipeline | null>(null);
  const audioKindRef = useRef<"native" | "clip" | "transcribe">("transcribe");
  const inputController = useRef(new AbortController());
  const streamAsrRef = useRef<StreamingAudioHandle | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const pendingTypedTask = useRef("");
  const rejectRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const settingsRef = useRef<ClientSettings | null>(null);
  const statusRef = useRef<DaemonStatus | null>(null);
  const expandedRef = useRef(false);
  const micOnRef = useRef(false);
  const sttQueueRef = useRef<Array<{ wav: Blob; target: string | null }>>([]);
  const sttBusyRef = useRef(false);

  settingsRef.current = settings;
  statusRef.current = status;
  expandedRef.current = expanded;
  micOnRef.current = micOn;

  // Drag detection state for the floating orb.
  const dragRef = useRef<{
    active: boolean;
    moved: boolean;
    startScreenX: number;
    startScreenY: number;
    lastScreenX: number;
    lastScreenY: number;
  }>({
    active: false,
    moved: false,
    startScreenX: 0,
    startScreenY: 0,
    lastScreenX: 0,
    lastScreenY: 0,
  });

  const showBriefToast = useCallback((msg: string, ms = 3200) => {
    setToastText(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      setToastText("");
      toastTimerRef.current = null;
    }, ms);
  }, []);

  const syncWindowLayout = useCallback(() => {
    if (!window.skydiveShell?.setOrbLayout) return;
    const forceOpen = Boolean(confirmReq);
    if (expanded || forceOpen) {
      const popH = popoverRef.current ? Math.ceil(popoverRef.current.getBoundingClientRect().height) : 132;
      const totalH = Math.min(540, Math.max(168, popH + 104));
      window.skydiveShell.setOrbLayout({
        expanded: true,
        width: EXPANDED_W,
        height: totalH,
      });
      return;
    }
    if (micOn || transcribing || toastText) {
      window.skydiveShell.setOrbLayout({
        expanded: false,
        width: STATUS_TOAST_W,
        height: STATUS_TOAST_H,
      });
      return;
    }
    window.skydiveShell.setOrbLayout({
      expanded: false,
      width: COLLAPSED_W,
      height: COLLAPSED_H,
    });
  }, [expanded, confirmReq, micOn, transcribing, toastText]);

  useLayoutEffect(() => {
    syncWindowLayout();
  }, [syncWindowLayout, latestNotice, showHistory, voiceHint, status?.state, status?.step]);

  // Keep server-side Silero VAD endpointing synced with agent execution state
  // (650ms idle for complete sentences vs 380ms active for fast barge-in/stop).
  useEffect(() => {
    streamAsrRef.current?.setAgentActive(Boolean(status?.active));
  }, [status?.active]);

  useEffect(() => {
    if (!popoverRef.current || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      syncWindowLayout();
    });
    ro.observe(popoverRef.current);
    return () => ro.disconnect();
  }, [expanded, confirmReq, syncWindowLayout]);

  const handingOff = useRef(false);
  const invalidateCapture = useCallback(() => {
    inputController.current.abort();
    inputController.current = new AbortController();
    sttQueueRef.current.length = 0;
    const stream = streamAsrRef.current;
    streamAsrRef.current = null;
    stream?.close();
    audioRef.current?.stop();
    audioRef.current = null;
    audioKindRef.current = "transcribe";
    micOnRef.current = false;
    setMicOn(false);
    setTranscribing(false);
    setAudioLevel(0);
    setVoiceHint("");
  }, []);
  const stopAll = useCallback((reason: string) => {
    cancelNarration();
    invalidateCapture();
    clientRef.current?.stop(reason);
  }, [invalidateCapture]);
  const withTargetFocus = useCallback(async (dispatch: () => void) => {
    if (handingOff.current) return;
    const signal = inputController.current.signal;
    setDispatchError("");
    handingOff.current = true;
    try {
      if (statusRef.current?.runtime === "real" && window.skydiveShell?.yieldFocus) {
        setExpanded(false);
        setShowHistory(false);
        if (!await window.skydiveShell.yieldFocus()) {
          setExpanded(true);
          setDispatchError("请先切换回目标窗口，再重试。");
          return;
        }
      }
      if (!signal.aborted) dispatch();
    } catch {
      setExpanded(true);
      setDispatchError("任务未发送，请检查连接和目标窗口后重试。");
    } finally {
      handingOff.current = false;
    }
  }, []);

  const approve = useCallback((id: string, hudClick = false) => {
    void withTargetFocus(() => {
      if (!clientRef.current?.resolveConfirmation(true, id, hudClick)) {
        setDispatchError("确认未送达，请等连接恢复后重新核对动作。");
      }
    });
  }, [withTargetFocus]);

  const chooseTargetOption = (requestId: string, option: ConfirmAlternative, hudClick: boolean) => {
    const choose = () => {
      if (!clientRef.current?.resolveConfirmation(false, requestId, hudClick, option)) {
        setDispatchError("选择未送达，请检查连接后重试。");
      } else if (option === "clarify") {
        inputRef.current?.focus();
      }
    };
    if (option === "clarify") choose();
    else void withTargetFocus(choose);
  };

  const submitCommand = useCallback(
    (rawText?: string, source: "text" | "voice" = "text", utterance?: string) => {
      // Keep the voice callbacks and the socket effect stable while editing.
      const text = (rawText ?? inputRef.current?.value ?? "").trim();
      if (!text || !clientRef.current || !statusRef.current) return;
      cancelNarration();
      const { active, session_id } = statusRef.current;
      const revision = settingsRef.current?.connection_revision;
      const signal = inputController.current.signal;
      const client = clientRef.current;
      void withTargetFocus(() => {
        const current = statusRef.current;
        if (clientRef.current !== client || (!utterance && (active !== current?.active || session_id !== current?.session_id)) ||
            revision !== settingsRef.current?.connection_revision || signal.aborted) {
          setExpanded(true);
          setDispatchError("任务已切换，请检查输入后重新发送。");
          return;
        }
        const guide = active && !utterance;
        const sent = guide ? client.sendGuidance(text) : client.startTask(text, source, utterance);
        if (!sent) {
          setExpanded(true);
          setDispatchError("连接已断开，内容未发送。请在连接恢复后重试。");
          return;
        }
        if (guide) showBriefToast("已发送补充指令", 1800);
        if (!guide) pendingTypedTask.current = rawText === undefined && source === "text" ? text : "";
        if (rawText === undefined) setInput((value) => value.trim() === text ? "" : value);
      });
    },
    [showBriefToast, withTargetFocus],
  );

  const dispatchSpokenText = useCallback(
    (rawText: string, utterance?: string) => {
      const text = rawText.trim();
      if (!text || !clientRef.current) return;
      if ((utterance || statusRef.current?.active) && isVoiceStopCommand(text)) {
        stopAll("voice_stop");
        showBriefToast(`🛑 语音已停止（“${text}”）`, 2400);
        return;
      }
      if (!statusRef.current?.active && isLikelyVoiceNoiseWhenIdle(text)) {
        showBriefToast("语音过短或重复，未提交任务。", 2000);
        return;
      }
      const curSettings = settingsRef.current;
      const autoSend = curSettings?.voice_auto_send !== false;
      if (autoSend) {
        if (statusRef.current?.active) {
          showBriefToast(`🎙 打断/插话：${text.slice(0, 30)}`, 2600);
        } else {
          showBriefToast(`🎙 ${text.slice(0, 34)}`, 2600);
        }
        submitCommand(text, "voice", utterance);
      } else {
        setInput(text);
        setExpanded(true);
        window.setTimeout(() => inputRef.current?.focus(), 60);
      }
    },
    [showBriefToast, stopAll, submitCommand],
  );

  const processRecordedWav = useCallback(
    async (wav: Blob) => {
      if (!clientRef.current) return;
      const signal = inputController.current.signal;
      const curSettings = settingsRef.current;
      const target = statusRef.current?.active ? statusRef.current.session_id : null;
      setTranscribing(true);
      setVoiceHint("正在识别语音...");
      try {
        const res = await clientRef.current.transcribeAudio(wav, {
          signal,
          revision: curSettings?.connection_revision,
          language: curSettings?.voice_lang || "",
          model: curSettings?.effective_stt_model || curSettings?.stt_model || "whisper-1",
        });
        if (signal.aborted) return;
        if (target !== (statusRef.current?.active ? statusRef.current.session_id : null)) {
          showBriefToast("任务已切换，已忽略上一条转写。");
          return;
        }
        if (!res.ok) {
          const errMsg = res.error || `语音识别失败 (HTTP ${res.status})`;
          setLatestNotice({
            id: `stt-err-${Date.now()}`,
            kind: "error",
            text: errMsg,
            ts: Date.now(),
          });
          setExpanded(true);
          showBriefToast("语音识别失败，请检查设置中的 API / STT 配置", 4000);
          return;
        }
        const text = (res.text || "").trim();
        if (!text) {
          if (!micOnRef.current) {
            showBriefToast("未识别到清晰语音，请再试一次", 2200);
          }
          return;
        }
        dispatchSpokenText(text);
      } catch (err) {
        if (signal.aborted) return;
        const msg = err instanceof Error ? err.message : String(err);
        setLatestNotice({
          id: `stt-ex-${Date.now()}`,
          kind: "error",
          text: `语音识别出错：${msg}`,
          ts: Date.now(),
        });
        setExpanded(true);
      } finally {
        if (!signal.aborted) {
          setTranscribing(false);
          setVoiceHint(micOnRef.current ? "自由说已开启 · 随时可说话或打断" : "");
          clientRef.current?.setVoiceState(micOnRef.current ? "listening" : "idle");
        }
      }
    },
    [showBriefToast, dispatchSpokenText],
  );

  const enqueueRecordedWav = useCallback(
    async (wav: Blob | null) => {
      if (!wav) {
        if (!micOnRef.current) setVoiceHint("");
        return;
      }
      // Keep queue bounded so rapid follow-up/barge-in phrases never back up.
      if (sttQueueRef.current.length >= 2) {
        sttQueueRef.current.shift();
      }
      const target = statusRef.current?.active ? statusRef.current.session_id : null;
      sttQueueRef.current.push({ wav, target });
      if (sttBusyRef.current) return;
      sttBusyRef.current = true;
      try {
        while (sttQueueRef.current.length > 0) {
          const next = sttQueueRef.current.shift();
          if (next && next.target === (statusRef.current?.active ? statusRef.current.session_id : null)) {
            await processRecordedWav(next.wav);
          }
        }
      } finally {
        sttBusyRef.current = false;
      }
    },
    [processRecordedWav],
  );

  const finishUtterance = useCallback(async (wav: Blob | null, kind: typeof audioKindRef.current) => {
    if (kind === "transcribe") return enqueueRecordedWav(wav);
    if (kind === "clip") {
      if (!wav) return;
      const client = clientRef.current;
      const revision = settingsRef.current?.connection_revision;
      if (!client || revision === undefined || statusRef.current?.active) {
        showBriefToast("无法提交整段语音。请检查连接并在当前任务结束后重试。");
        return;
      }
      if (wav.size > 44 + 16000 * 2 * 6) {
        invalidateCapture();
        client.setVoiceState("idle");
        showBriefToast("录音超过 6 秒，已关闭麦克风。请用短句重试。");
        return;
      }
      await withTargetFocus(() => {
        if (client !== clientRef.current || revision !== settingsRef.current?.connection_revision) return;
        const signal = inputController.current.signal;
        void client.startVoiceClip(wav, revision, signal).catch((err: Error) => {
          if (signal.aborted) return;
          setExpanded(true);
          setDispatchError(err.message);
        });
      });
      return;
    }
    clientRef.current?.endAudio();
    if (wav && !statusRef.current?.active) {
      submitCommand("Listen to the spoken instruction in the audio clip and act on the screenshot.", "voice");
    }
  }, [enqueueRecordedWav, invalidateCapture, showBriefToast, submitCommand, withTargetFocus]);

  const toggleVoice = useCallback(async () => {
    const continuous = settingsRef.current?.gateway_profile === "continuous" && !!settingsRef.current?.gateway_url;
    if (micOnRef.current) {
      if (continuous) {
        invalidateCapture();
        clientRef.current?.setVoiceState("idle");
        return;
      }
      const pipeline = audioRef.current;
      const streamAsr = streamAsrRef.current;
      audioRef.current = null;
      micOnRef.current = false;
      setMicOn(false);
      setAudioLevel(0);
      if (streamAsr) {
        pipeline?.stop();
        if (streamAsr.isOpen()) await streamAsr.flush();
        streamAsr.close();
        if (streamAsrRef.current !== streamAsr) return;
        streamAsrRef.current = null;
        setVoiceHint("");
        clientRef.current?.setVoiceState("idle");
        return;
      }
      if (pipeline) {
        const { wav } = pipeline.stopAndExportWav();
        await finishUtterance(wav, audioKindRef.current);
        if (!wav || audioKindRef.current !== "transcribe") {
          setVoiceHint("");
          clientRef.current?.setVoiceState("idle");
        }
      } else {
        setVoiceHint("");
        clientRef.current?.setVoiceState("idle");
      }
      return;
    }

    if (streamAsrRef.current || audioRef.current) return;
    cancelNarration();

    const capture = inputController.current.signal;
    const startClientVad = async (backend?: string) => {
      if (capture.aborted || audioRef.current) return;
      const input = resolveRecordedInput(settingsRef.current, backend);
      if (input === "off" || input === "unavailable") {
        setVoiceHint("");
        setDispatchError(input === "off" ? "当前只用键盘输入。可在设置中选择语音输入方式。" : "语音服务不可用，请检查输入方式和服务地址。");
        setExpanded(true);
        return;
      }
      const native = input === "native";
      audioKindRef.current = input;
      setVoiceHint(native ? "原生语音 · 音频发送至实时网关" : input === "clip" ? "整段音频 · 断句后发送，限 6 秒" : "断句后转写");
      const pipeline = new VoiceAudioPipeline({
        onPcmChunk: native ? (chunk) => {
          if (!capture.aborted && !clientRef.current?.sendAudioChunk(chunk)) {
            stopAll("audio_backpressure");
            showBriefToast("语音连接中断或积压，请重新说一次。", 3000);
          }
        } : undefined,
        onLevel: (lvl, speaking) => {
          setAudioLevel(lvl);
          if (speaking) cancelNarration();
        },
        onSpeechStart: () => {
          if (continuous && native && !capture.aborted) clientRef.current?.setVoiceState("speaking");
          cancelNarration();
          setVoiceHint(statusRef.current?.active ? "🎙 检测到插话，正在听..." : "🎙 正在聆听...");
        },
        onSpeechEnd: continuous && native ? () => {
          if (!capture.aborted) {
            clientRef.current?.endAudio();
            setVoiceHint("持续推流中 · 等待模型响应");
          }
        } : undefined,
        onUtterance: (wav) => {
          if (!capture.aborted) void finishUtterance(wav, input);
        },
        onError: (msg) => {
          if (capture.aborted || audioRef.current !== pipeline) return;
          if (continuous) clientRef.current?.setVoiceState("idle");
          audioRef.current = null;
          setMicOn(false);
          setAudioLevel(0);
          setVoiceHint("");
          setLatestNotice({
            id: `mic-err-${Date.now()}`,
            kind: "error",
            text: `无法启动麦克风：${msg}`,
            ts: Date.now(),
          });
          setExpanded(true);
        },
      });

      audioRef.current = pipeline;
      await pipeline.start({
        continuous: true,
        utteranceSilenceMs: 550,
        preRollMs: 350,
        maxUtteranceMs: input === "clip" ? 6500 : 15000,
      });
      if (capture.aborted || audioRef.current !== pipeline) {
        pipeline.stop();
        return;
      }
      if (pipeline.active) {
        micOnRef.current = true;
        setMicOn(true);
        clientRef.current?.setVoiceState("listening");
      } else {
        audioRef.current = null;
        setVoiceHint("");
      }
    };

    const client = clientRef.current;
    if (!client) return;
    if (voiceInput(settingsRef.current) !== "probe") {
      await startClientVad();
      return;
    }
    setVoiceHint("正在连接流式语音...");
    let utterance: string | undefined;
    let handle: StreamingAudioHandle | null = null;
    handle = client.openStreamingAudio({
      onReady: async () => {
        if (capture.aborted || audioRef.current) {
          handle?.close();
          return;
        }
        // Streaming ASR path: PCM goes to the streaming ASR socket only. The
        // gateway step model receives the final transcript; forwarding raw PCM to
        // /ws as well duplicated audio and triggered 6s pre-session buffering.
        const pipeline = new VoiceAudioPipeline({
          onPcmChunk: (chunk) => {
            if (!capture.aborted) handle?.sendPcm(chunk);
          },
          onSpeechStart: () => {
            if (continuous && !capture.aborted) client.interruptForSpeech();
          },
          onLevel: (lvl) => setAudioLevel(lvl),
          onError: (msg) => {
            if (capture.aborted || audioRef.current !== pipeline) return;
            if (continuous) client.setVoiceState("idle");
            handle?.close();
            streamAsrRef.current = null;
            audioRef.current = null;
            setMicOn(false);
            setAudioLevel(0);
            setVoiceHint("");
            setLatestNotice({
              id: `mic-err-${Date.now()}`,
              kind: "error",
              text: `无法启动麦克风：${msg}`,
              ts: Date.now(),
            });
            setExpanded(true);
          },
        });
        audioRef.current = pipeline;
        streamAsrRef.current = handle;
        await pipeline.start({ streamOnly: true });
        if (capture.aborted || audioRef.current !== pipeline) {
          pipeline.stop();
          handle?.close();
          return;
        }
        if (pipeline.active) {
          micOnRef.current = true;
          setMicOn(true);
          handle?.setAgentActive(Boolean(statusRef.current?.active));
          setVoiceHint(continuous ? "持续推流中 · 流式转写" : "流式转写 · 随时开口打断");
          clientRef.current?.setVoiceState("listening");
        } else {
          handle?.close();
          streamAsrRef.current = null;
          audioRef.current = null;
          setVoiceHint("");
        }
      },
      onVad: (speaking) => {
        if (capture.aborted) return;
        if (continuous) {
          if (speaking) utterance = crypto.randomUUID();
          client.setVoiceState(speaking ? "speaking" : "listening", utterance);
        }
        if (speaking) {
          cancelNarration();
          setToastText("");
          setVoiceHint(statusRef.current?.active ? "🎙 检测到插话，正在听..." : "🎙 正在聆听...");
        } else if (micOnRef.current) {
          setVoiceHint(continuous ? "持续推流中 · 流式转写" : "流式转写 · 随时开口打断");
        }
      },
      onPartial: (text) => {
        if (capture.aborted) return;
        const clean = text.trim();
        if (!clean) return;
        cancelNarration();
        setToastText("");
        setVoiceHint(`🎙 ${clean}…`);
        // Instant mid-utterance stop barge-in: no need to wait for trailing silence!
        if (statusRef.current?.active && isVoiceStopCommand(clean)) {
          stopAll("voice_stop");
          showBriefToast(`🛑 瞬间急停（“${clean}”）`, 2200);
        }
      },
      onFinal: (text) => {
        if (capture.aborted) return;
        const clean = text.trim();
        if (micOnRef.current) {
          setVoiceHint(continuous ? "持续推流中 · 流式转写" : "流式转写 · 随时开口打断");
        }
        const completed = utterance;
        utterance = undefined;
        if (!clean || (continuous && !completed)) return;
        dispatchSpokenText(clean, completed);
      },
      onUnavailable: (reason, backend) => {
        if (streamAsrRef.current === handle) {
          streamAsrRef.current = null;
        }
        if (capture.aborted) return;
        if (reason.startsWith("local_asr_") && settingsRef.current?.local_asr?.enabled) {
          setVoiceHint("");
          setDispatchError(localAsrError(reason.slice("local_asr_".length)));
          setExpanded(true);
          return;
        }
        void startClientVad(backend);
      },
      onClose: () => {
        if (streamAsrRef.current === handle) {
          streamAsrRef.current = null;
          if (audioRef.current) {
            invalidateCapture();
            client.setVoiceState("idle");
            showBriefToast("流式语音连接已断开", 2400);
          }
        }
      },
    }, settingsRef.current?.connection_revision);
    streamAsrRef.current = handle;
  }, [dispatchSpokenText, finishUtterance, invalidateCapture, showBriefToast, stopAll]);

  // Connect daemon + wire Electron shell events.
  useEffect(() => {
    let mounted = true;
    let client: DaemonClient | null = null;

    async function init() {
      const cfg = window.skydiveShell
        ? await window.skydiveShell.getConfig()
        : { daemonHttp: DEFAULT_HTTP, daemonWs: DEFAULT_WS, runMode: "real", platform: "web", alwaysOnTop: true, shareHud: false };
      if (!mounted) return;
      setPinned(Boolean(cfg.alwaysOnTop ?? true));
      setShareHud(Boolean(cfg.shareHud));
      setDemo(cfg.runMode === "demo");
      setDaemonHttp(cfg.daemonHttp.replace(/\/+$/, ""));

      client = new DaemonClient(cfg.daemonHttp, cfg.daemonWs, {
        onConnectionChange: (ok) => {
          setConnected(ok);
          if (!ok) {
            pendingTypedTask.current = "";
            invalidateCapture();
            if (handingOff.current) {
              setExpanded(true);
              setDispatchError("连接已断开，请在恢复后重新核对任务。");
            }
            setStatus(null);
            setConfirmReq(null);
          }
        },
        onVoiceStopped: () => {
          cancelNarration();
          invalidateCapture();
        },
        onSnapshot: (st, cfgSettings) => {
          settingsRef.current = cfgSettings;
          setStatus(st);
          setSettings(cfgSettings);
        },
        onSettings: (next) => {
          const previous = settingsRef.current;
          if (previous && (previous.connection_revision !== next.connection_revision ||
              previous.voice_input !== next.voice_input || previous.gateway_url !== next.gateway_url ||
              previous.gateway_profile !== next.gateway_profile ||
              previous.effective_base_url !== next.effective_base_url ||
              previous.effective_model !== next.effective_model ||
              previous.effective_stt_base_url !== next.effective_stt_base_url ||
              previous.has_stt_api_key !== next.has_stt_api_key ||
              previous.stt_model !== next.stt_model)) {
            const wasListening = !!audioRef.current;
            invalidateCapture();
            if (wasListening) {
              client?.setVoiceState("idle");
              showBriefToast("连接已更改，已关闭麦克风。需要语音时请重新开启。");
            }
          }
          settingsRef.current = next;
          setSettings(next);
          setStatus((prev) =>
            prev
              ? {
                  ...prev,
                  gateway_mode: Boolean(next.gateway_url),
                  gateway_url: next.gateway_url || "",
                }
              : prev,
          );
        },
        onStatusPatch: (patch) => {
          if (patch.state === "idle" || (patch.task && patch.task !== pendingTypedTask.current)) {
            pendingTypedTask.current = "";
          }
          setStatus((prev) => (prev ? { ...prev, ...patch } : prev));
        },
        onConfirmRequest: (req) => {
          setConfirmReq(req);
          if (req) {
            setShowHistory(false);
            setExpanded(true);
          }
        },
        onTimeline: (item) => {
          setHistory((prev) => [...prev.slice(-24), item]);
          if (
            item.kind === "done" ||
            item.kind === "ask" ||
            item.kind === "error" ||
            item.kind === "message" ||
            item.kind === "action"
          ) {
            setLatestNotice(item);
          }
          if (item.kind === "ask") {
            setShowHistory(false);
            setExpanded(true);
          } else if (item.kind === "done") {
            showBriefToast(item.text.slice(0, 64), 4200);
          } else if (item.kind === "action" && item.ok === false) {
            showBriefToast(item.text.slice(0, 64), 4000);
          } else if (item.kind === "error") {
            if (item.code === "protected_document" || item.code === "protected_screen") {
              const retry = pendingTypedTask.current;
              if (retry) setInput((value) => value || retry);
              setShowHistory(false);
              setExpanded(true);
              setDispatchError(item.text);
              return;
            }
            showBriefToast(`错误：${item.text.slice(0, 48)}`, 4500);
          }
        },
        onOverlay: (overlayMsg: OverlayEventMessage) => {
          window.skydiveShell?.pushOverlay(overlayMsg);
        },
        onFrame: () => {
          // Floating orb does not subscribe to preview frames.
        },
        onSpokenMessage: (text) => {
          speakNarration(text, Boolean(settingsRef.current?.voice_tts));
        },
      });
      clientRef.current = client;
      client.setWantFrames(false);
      client.connect();
    }

    init();

    const offFocus = window.skydiveShell?.onFocusInput(() => {
      setExpanded(true);
      // Let the existing keyboard shortcut reach an approval without a mouse takeover.
      window.setTimeout(() => (rejectRef.current ?? inputRef.current)?.focus(), 60);
    });
    const offToggleInput = window.skydiveShell?.onToggleInput(() => {
      setExpanded((prev) => {
        const next = !prev;
        if (next) {
          window.setTimeout(() => inputRef.current?.focus(), 60);
        } else {
          setShowHistory(false);
          window.setTimeout(() => window.skydiveShell?.releaseFocus(), 30);
        }
        return next;
      });
    });
    const offToggleVoice = window.skydiveShell?.onToggleVoice(() => {
      void toggleVoice();
    });
    const offPauseResume = window.skydiveShell?.onTogglePauseResume(() => {
      void withTargetFocus(() => clientRef.current?.resume());
    });
    const offToggleRec = window.skydiveShell?.onToggleRecording(() => {
      const nextRec = !Boolean(settingsRef.current?.record_trajectory);
      clientRef.current?.setRecording(nextRec);
      showBriefToast(nextRec ? "已开启轨迹录制 (IR)" : "已停止轨迹录制", 2000);
    });
    const offStop = window.skydiveShell?.onEmergencyStop((d) => {
      stopAll(d?.reason || "hotkey");
      showBriefToast("已紧急停止任务", 2000);
    });
    const offPin = window.skydiveShell?.onPinChanged((isPinned) => setPinned(isPinned));

    return () => {
      mounted = false;
      offFocus?.();
      offToggleInput?.();
      offToggleVoice?.();
      offPauseResume?.();
      offToggleRec?.();
      offStop?.();
      offPin?.();
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
      invalidateCapture();
      if (clientRef.current === client) clientRef.current = null;
      client?.disconnect();
    };
  }, [invalidateCapture, showBriefToast, stopAll, toggleVoice, withTargetFocus]);

  // Keyboard shortcuts inside orb window: Esc collapses, double Esc stops, Y/N resolves confirm.
  useEffect(() => {
    let lastEsc = 0;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        const now = performance.now();
        if (lastEsc > 0 && now - lastEsc < 800 && !ev.repeat) {
          stopAll("esc_twice");
          lastEsc = 0;
          return;
        }
        lastEsc = now;
        if (expandedRef.current && !confirmReq) {
          setExpanded(false);
          setShowHistory(false);
          window.setTimeout(() => window.skydiveShell?.releaseFocus(), 30);
        }
      } else if (confirmReq && !ev.repeat && !ev.isComposing && !ev.ctrlKey && !ev.metaKey && !ev.altKey && document.activeElement !== inputRef.current) {
        if (ev.key.toLowerCase() === "y") {
          approve(confirmReq.request_id);
        } else if (ev.key.toLowerCase() === "n") {
          clientRef.current?.resolveConfirmation(false, confirmReq.request_id);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [confirmReq, approve, stopAll]);

  // Pointer drag vs click handling on the floating orb.
  const onOrbPointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      active: true,
      moved: false,
      startScreenX: e.screenX,
      startScreenY: e.screenY,
      lastScreenX: e.screenX,
      lastScreenY: e.screenY,
    };
  };

  const onOrbPointerMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!dragRef.current.active) return;
    const totalDx = e.screenX - dragRef.current.startScreenX;
    const totalDy = e.screenY - dragRef.current.startScreenY;
    if (!dragRef.current.moved && Math.hypot(totalDx, totalDy) > 4) {
      dragRef.current.moved = true;
    }
    if (dragRef.current.moved) {
      const dx = e.screenX - dragRef.current.lastScreenX;
      const dy = e.screenY - dragRef.current.lastScreenY;
      dragRef.current.lastScreenX = e.screenX;
      dragRef.current.lastScreenY = e.screenY;
      if (dx !== 0 || dy !== 0) {
        window.skydiveShell?.moveOrbBy(dx, dy);
      }
    }
  };

  const onOrbPointerUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!dragRef.current.active) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    const wasMoved = dragRef.current.moved;
    dragRef.current.active = false;
    dragRef.current.moved = false;
    if (wasMoved) return;

    // If currently recording in collapsed mode, clicking the orb stops & transcribes.
    if (micOn && !expanded) {
      void toggleVoice();
      return;
    }

    setExpanded((prev) => {
      const next = !prev;
      if (next) {
        window.setTimeout(() => inputRef.current?.focus(), 60);
      } else {
        setShowHistory(false);
        window.setTimeout(() => window.skydiveShell?.releaseFocus(), 30);
      }
      return next;
    });
  };

  const onOrbContextMenu = (e: React.MouseEvent) => {
    e.preventDefault();
    window.skydiveShell?.showOrbContextMenu({
      expanded,
      active: Boolean(status?.active),
      paused: status?.state === "paused",
      recording: Boolean(settings?.record_trajectory),
      micOn,
      pinned,
      runtime: status?.runtime || "real",
    });
  };

  const engineState = status?.state || "idle";
  const isGatewayMode = Boolean(status?.gateway_mode || settings?.gateway_url);
  const useCodex = !isGatewayMode && settings?.provider === "codex";
  const needsApiSetup =
    connected &&
    settings !== null &&
    !isGatewayMode && !useCodex &&
    !settings.has_api_key &&
    !isLocalUrl(settings.base_url || settings.effective_base_url || "");

  const orbMood = !connected
    ? "offline"
    : confirmReq
      ? "confirm"
      : micOn
        ? "listening"
        : transcribing
          ? "transcribing"
          : engineState === "paused"
            ? "paused"
            : status?.active
              ? "running"
              : "idle";

  const showCompactToast = !expanded && !confirmReq && Boolean(micOn || transcribing || toastText);
  const pulseScale = micOn ? 1 + Math.min(0.45, audioLevel * 0.55) : 1;

  const gatewayHostLabel = (() => {
    const raw = status?.gateway_url || settings?.gateway_url || "";
    if (!raw) return "Gateway";
    try {
      const u = new URL(raw);
      return status?.route ? `Gateway · ${status.route}` : `Gateway · ${u.host}`;
    } catch {
      return status?.route ? `Gateway · ${status.route}` : "Gateway";
    }
  })();

  const surface = status?.runtime === "virtual" ? "模拟桌面" : status?.runtime === "browser" ? "隔离网页" : "真实桌面";
  const planner = demo ? "脚本演示" : settings?.vision_only ? "纯视觉" : settings?.local_fast_commands ? "混合" : "模型";
  const pathSummary = plannerSummary(status?.planner, status?.first_proposal);
  const recent = history.slice(-8);
  const stateLabel = !connected
    ? "正在连接..."
    : micOn
      ? "聆听中"
      : transcribing
        ? "识别中"
        : engineState === "paused"
          ? "已暂停（你已接管鼠标）"
          : engineState === "waiting_user"
            ? "等待补充指令"
            : status?.active
              ? `执行中 · 第 ${status.step || 1} 步`
              : isGatewayMode
                ? gatewayHostLabel
                : settings?.effective_model || settings?.model || (useCodex ? "Codex CLI" : "就绪");
  const statusText = [
    status?.active && stateLabel,
    shareHud && "共享可见",
    connected && status && surface,
    connected && status && planner,
    useCodex && settings?.codex_fast && "已请求 Fast",
    !status?.active && stateLabel,
  ].filter(Boolean).join(" · ");

  return (
    <div className="orb-stage">
      {/* Compact floating toast when collapsed (voice listening / result feedback) */}
      {showCompactToast && (
        <div className={`mini-toast ${micOn ? "listening" : ""}`}>
          {micOn ? (
            <div className="mini-voice-row">
              <span className="voice-dot" />
              <span>{toastText || voiceHint || "自由说已开启..."}</span>
              <button
                type="button"
                className="mini-stop-mic"
                onClick={() => void toggleVoice()}
              >
                闭麦
              </button>
            </div>
          ) : transcribing ? (
            <span>正在转写语音...</span>
          ) : (
            <span className="mini-toast-text">{toastText}</span>
          )}
        </div>
      )}

      {/* Expanded Floating Input Bubble */}
      {(expanded || Boolean(confirmReq)) && (
        <div ref={popoverRef} className={confirmReq ? "orb-popover with-confirmation" : "orb-popover"}>
          <div className="pop-header">
            <span className={`pop-dot ${orbMood}`} />
            <span className="pop-status" title={shareHud ? `${statusText}（任务和确认内容可能被录屏）` : statusText}>
              {statusText}
            </span>
            <span className="pop-spacer" />

            {showHolo && holo && holo.connection_revision === settings?.connection_revision && (
              <button className={`pop-pill holo ${holo.state}`} type="button"
                      title={holo.state === "failed" ? holoFailure(holo) : "查看本机精定位和显存使用情况"}
                      onClick={() => window.skydiveShell?.openSettings()}>
                Holo {holoSummary(holo)}
              </button>
            )}
            {status && status.runtime !== "real" && window.skydiveShell && (
              <button className="pop-pill" type="button" onClick={() => window.skydiveShell?.openInspector()}
                      title="打开本地控制台查看画面">画面</button>
            )}
            {status?.active && engineState === "paused" && (
              <button
                type="button"
                className="pop-pill resume"
                onClick={() => {
                  void withTargetFocus(() => clientRef.current?.resume());
                }}
              >
                ▶ 继续
              </button>
            )}

            {status?.active && (
              <button
                type="button"
                className="pop-pill stop"
                onClick={() => stopAll("user")}
              >
                ■ 停止
              </button>
            )}

            {(recent.length > 0 || pathSummary) && (
              <button
                type="button"
                className={`pop-icon-btn ${showHistory ? "active" : ""}`}
                onClick={() => setShowHistory((v) => !v)}
                title="查看最近动态"
              >
                ≡
              </button>
            )}

            <button
              type="button"
              className="pop-icon-btn"
              onClick={() => window.skydiveShell?.openSettings()}
              title="打开设置"
            >
              ⚙
            </button>

            {!confirmReq && (
              <button
                type="button"
                className="pop-icon-btn"
                onClick={() => {
                  setExpanded(false);
                  setShowHistory(false);
                  window.setTimeout(() => window.skydiveShell?.releaseFocus(), 30);
                }}
                title="收起 (Esc)"
              >
                ✕
              </button>
            )}
          </div>

          {needsApiSetup && (
            <div className="setup-banner">
              <span>尚未配置 LLM API Key</span>
              <button
                type="button"
                className="setup-btn"
                onClick={() => window.skydiveShell?.openSettings()}
              >
                前往设置 →
              </button>
            </div>
          )}

          {confirmReq && (
            <div className="confirm-box">
              <div className="confirm-head">{["unverified_target", "visual_disagreement"].includes(confirmReq.category)
                ? "请核对点击位置" : `⚠ 安全拦截 (${confirmReq.category})`}</div>
              <div className="confirm-desc">{confirmReq.describe}</div>
              <div className="confirm-reason">{confirmReq.category === "unverified_target"
                ? "无法核对你指定的控件。仅在确认位置正确时允许执行。"
                : confirmReq.category === "visual_disagreement"
                  ? "Holo 建议的位置偏离过大，已舍弃。仅在确认原位置正确时允许点击。"
                  : confirmReq.reason}</div>
              {confirmReq.category === "unverified_target" && !!confirmReq.alternatives?.length &&
                <div className="confirm-btns alternatives">
                  {TARGET_OPTIONS.filter(({ id }) => confirmReq.alternatives?.includes(id)).map(({ id, label }) =>
                    <button key={id} type="button" className="cbtn deny"
                      onClick={event => chooseTargetOption(confirmReq.request_id, id, event.isTrusted && event.detail > 0)}>
                      {label}
                    </button>
                  )}
                </div>}
              {settings?.takeover_guard && (
                <div className="confirm-reason">
                  点击允许后请暂时不要移动鼠标。也可按 Ctrl+Shift+Space，确认“拒绝”按钮获得焦点后，按 Y 允许或 N 拒绝。
                </div>
              )}
              <div className="confirm-btns">
                <button
                  ref={rejectRef}
                  type="button"
                  className="cbtn deny"
                  onClick={() => clientRef.current?.resolveConfirmation(false, confirmReq.request_id)}
                >
                  拒绝 (N)
                </button>
                <button
                  type="button"
                  className="cbtn allow"
                  onClick={(event) => approve(confirmReq.request_id, event.isTrusted && event.detail > 0)}
                >
                  允许执行 (Y)
                </button>
              </div>
            </div>
          )}

          {(micOn || transcribing) && (
            <div className="voice-bar">
              <span className={`voice-dot ${transcribing ? "spin" : ""}`} />
              <span className="voice-bar-text">{voiceHint || (transcribing ? "正在识别语音..." : "正在聆听...")}</span>
              {micOn && (
                <div className="voice-meter">
                  <div className="voice-meter-fill" style={{ width: `${Math.max(8, Math.round(audioLevel * 100))}%` }} />
                </div>
              )}
            </div>
          )}

          {dispatchError && <div className="notice-line error" role="alert">{dispatchError}</div>}
          {!showHistory && latestNotice && !dispatchError && (
            <div className={`notice-line ${latestNotice.ok === false ? "error" : latestNotice.kind}`}>
              <span className="notice-text">{latestNotice.text}</span>
            </div>
          )}

          {showHistory && (recent.length > 0 || pathSummary) && (
            <div className="mini-history">
              {pathSummary && !recent.some(item => item.text === pathSummary) && (
                <div className="hist-item">
                  <span className="hist-tag">路径</span>
                  <span className="hist-text">{pathSummary}</span>
                </div>
              )}
              {recent.map((item) => (
                <div key={item.id} className={`hist-item ${item.kind}`}>
                  <span className="hist-tag">{item.kind}</span>
                  <span className="hist-text">{item.text}</span>
                </div>
              ))}
            </div>
          )}

          <form
            className="input-pill"
            onSubmit={(e) => {
              e.preventDefault();
              submitCommand();
            }}
          >
            <input
              ref={inputRef}
              className="pill-input"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={
                engineState === "waiting_user"
                  ? "补充目标名称或位置，回车继续..."
                  : status?.active
                    ? "输入文字回车中途插话或改指令..."
                    : "说一句或输入任务，回车执行..."
              }
              disabled={!connected}
            />
            <button
              type="button"
              className={`mic-btn ${micOn ? "recording" : ""} ${transcribing ? "busy" : ""}`}
              onClick={() => void toggleVoice()}
              disabled={!connected || (!micOn && voiceInput(settings) === "off")}
              title={micOn ? "关闭麦克风 (Ctrl+Shift+V)" : voiceInput(settings) === "off" ? "已选择仅键盘输入" : "开启语音输入 (Ctrl+Shift+V)"}
            >
              <MicIcon size={16} />
            </button>
            <button
              type="submit"
              className="send-circle-btn"
              disabled={!connected || !status || !input.trim()}
              title="发送执行"
            >
              <SendIcon size={14} />
            </button>
          </form>
        </div>
      )}

      {/* Floating Orb Anchor (fixed at bottom-right of transparent window) */}
      <div className="orb-anchor">
        {micOn && (
          <span
            className="orb-voice-ring"
            style={{ transform: `scale(${pulseScale.toFixed(3)})` }}
          />
        )}
        <button
          type="button"
          className={`orb-btn ${orbMood} ${expanded ? "is-open" : ""}`}
          onPointerDown={onOrbPointerDown}
          onPointerMove={onOrbPointerMove}
          onPointerUp={onOrbPointerUp}
          onContextMenu={onOrbContextMenu}
          title="左键点击展开输入 · 按住拖动位置 · 右键菜单"
        >
          <span className="orb-sheen" />
          <span className="orb-core">
            {micOn ? <MicIcon size={22} /> : <OrbLogoIcon />}
          </span>
          {status?.active && (status.step || 0) > 0 && (
            <span className="orb-step-badge">{status.step}</span>
          )}
          {needsApiSetup && !status?.active && <span className="orb-alert-dot" />}
        </button>
      </div>
    </div>
  );
}
