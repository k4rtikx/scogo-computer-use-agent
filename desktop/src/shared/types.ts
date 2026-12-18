export interface ShellConfig {
  daemonHttp: string;
  daemonWs: string;
  runMode: string;
  shareHud?: boolean;
  shareSettings?: boolean;
  platform: string;
  alwaysOnTop?: boolean;
}

export interface SkydiveShellBridge {
  getConfig: () => Promise<ShellConfig>;
  setOrbLayout: (layout: {
    expanded: boolean;
    width: number;
    height: number;
    anchor?: "bottom-right" | "auto";
  }) => void;
  moveOrbBy: (dx: number, dy: number) => void;
  showOrbContextMenu: (state: {
    expanded: boolean;
    active: boolean;
    paused: boolean;
    recording: boolean;
    micOn: boolean;
    pinned: boolean;
    runtime: "real" | "virtual" | "browser";
  }) => void;
  openSettings: () => void;
  closeSettings: () => void;
  minimizeSettings: () => void;
  minimizeHud: () => void;
  releaseFocus: () => void;
  yieldFocus?: () => Promise<boolean>;
  togglePin: () => void;
  openInspector: () => void;
  quit: () => void;
  pushOverlay: (payload: OverlayEventMessage) => void;
  onFocusInput: (cb: () => void) => () => void;
  onToggleInput: (cb: () => void) => () => void;
  onToggleVoice: (cb: () => void) => () => void;
  onTogglePauseResume: (cb: () => void) => () => void;
  onToggleRecording: (cb: () => void) => () => void;
  onEmergencyStop: (cb: (data: { reason?: string }) => void) => () => void;
  onPinChanged: (cb: (pinned: boolean) => void) => () => void;
  onOverlayEvent: (cb: (payload: OverlayEventMessage) => void) => () => void;
}

declare global {
  interface Window {
    skydiveShell?: SkydiveShellBridge;
  }
}

export type EngineState =
  | "idle"
  | "running"
  | "paused"
  | "waiting_confirmation"
  | "waiting_user";

export type ConfirmAlternative = "reobserve" | "point" | "clarify";

export interface ConfirmRequest {
  request_id: string;
  step: number;
  describe: string;
  decision: string;
  category: string;
  alternatives?: ConfirmAlternative[];
  reason: string;
  action: Record<string, unknown>;
}

export interface DaemonStatus {
  state: EngineState;
  active: boolean;
  session_id: string | null;
  task: string | null;
  step: number;
  stop_reason: string | null;
  runtime: "real" | "virtual" | "browser";
  screen: [number, number];
  provider?: string;
  model?: string;
  planner?: string;
  first_proposal?: string;
  ownership?: "agent" | "user";
  gateway_mode: boolean;
  gateway_url: string;
  route: string | null;
  recording: boolean;
  auto_overlay: boolean;
  input_tokens: number;
  output_tokens: number;
  budget_tokens: number;
  confirmation: ConfirmRequest | null;
}

export type VoiceInput = "auto" | "off" | "shared" | "whisper" | "gateway" | "clip" | "stream" | "native";
export type VoiceRoute = Exclude<VoiceInput, "auto"> | "native" | "unavailable";

export type LocalAsrStatus = {
  enabled: boolean;
  state: "disabled" | "starting" | "loading" | "downloading" | "ready" | "external" | "failed" | "stopping";
  reason: string;
};

export interface ClientSettings {
  connection_revision?: number;
  connection?: {
    architecture: "A" | "B";
    transport: "direct" | "gateway";
    mode: "step" | "realtime";
    voice: VoiceRoute;
    problem: string;
  };
  voice_input?: VoiceInput;
  persist_settings?: boolean;
  tier_mode?: string;
  l2_base_url?: string;
  skip_duplicate_l2?: boolean;
  grounder_base_url?: string;
  grounder_model?: string;
  grounder_zoom_crop?: boolean;
  holo_supported?: boolean;
  holo_nf4?: boolean;
  holo_precision?: "auto" | "bf16" | "nf4";
  holo_load?: "auto" | "startup" | "on_demand" | "manual";
  holo_idle_minutes?: number;
  monitor?: "auto" | "off";
  gateway_monitor_origin?: string;
  grounding_anchor?: boolean;
  share_controls?: boolean;
  windows_uia?: { status: string; count: number };
  windows_uia_actions?: boolean;
  max_steps?: number;
  provider: string;
  model: string;
  effective_model: string;
  base_url: string;
  effective_base_url: string;
  has_api_key: boolean;
  codex_fast?: boolean;
  openai_tool_calling?: boolean;
  openai_json_format?: "pixel" | "normalized" | "norm1000" | "flash";
  flash_thinking?: "auto" | "off" | "low";
  openai_hd_points?: boolean;
  focus_guard?: boolean;
  focus_guard_windows?: string;
  voice_lang?: string;
  stt_base_url?: string;
  effective_stt_base_url?: string;
  has_stt_api_key?: boolean;
  local_asr?: LocalAsrStatus;
  stt_model?: string;
  effective_stt_model?: string;
  voice_auto_send?: boolean;
  voice_tts?: boolean;
  gateway_url: string;
  has_gateway_token: boolean;
  gateway_profile: string;
  vision_only?: boolean;
  local_fast_commands?: boolean;
  policy: "strict" | "balanced" | "permissive" | "guide";
  auto_overlay: boolean;
  record_trajectory: boolean;
  takeover_guard: boolean;
  temporal_context: boolean;
  stream_actions: boolean;
  realtime: boolean;
  fps: number;
  cursor_speed: number;
}

export interface ProviderTestResult {
  ok: boolean;
  status: number;
  latency_ms: number;
  models: string[];
  error?: string;
  url?: string;
}

export interface GatewayTestResult {
  ok: boolean;
  latency_ms: number;
  gateway_url: string;
  health_url?: string;
  health_ok?: boolean;
  version?: string;
  modes: string[];
  active_sessions?: number;
  capabilities?: { continuous?: string; live_vision?: boolean; incremental_audio?: boolean };
  code?: string;
  error?: string;
}

export interface TranscribeResult {
  ok: boolean;
  status: number;
  latency_ms: number;
  text: string;
  error?: string;
  url?: string;
}

export interface NormCoords {
  x?: number;
  y?: number;
  to_x?: number;
  to_y?: number;
  path?: [number, number][];
  amount?: number;
}

export interface AutoOverlayEvent {
  step: number;
  action_type: string;
  shape: "circle" | "arrow" | "rect" | "highlight" | "text";
  x: number;
  y: number;
  to_x?: number | null;
  to_y?: number | null;
  norm?: NormCoords;
  label?: string;
  ttl_ms: number;
  expires_at: number;
}

export interface OverlayEventMessage {
  kind: "auto_overlay" | "annotation" | "clear" | "state";
  state?: EngineState;
  runtime?: "real" | "virtual" | "browser";
  screen?: [number, number];
  item?: AutoOverlayEvent;
  annotation?: Record<string, unknown>;
  expires_at?: number;
}

export interface FrameMessage {
  jpeg: string;
  w: number;
  h: number;
  seq: number;
  ts: number;
  capture_ms?: number;
  encode_ms?: number;
}

export interface TimelineItem {
  id: string;
  code?: string;
  kind: "thought" | "message" | "action" | "safety" | "error" | "done" | "ask" | "recording";
  text: string;
  detail?: string;
  ok?: boolean;
  ts: number;
}
