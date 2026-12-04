/**
 * Shapes of the engine's `ai` endpoints (src/cellquant/api/schemas/ai.py).
 * Every string in them that came from the dataset or the model is data: it is
 * shown as text, never as HTML.
 */

export const ALLOWED_MODELS = ['claude-opus-5-5', 'claude-sonnet-5-5', 'claude-fable-5-2'] as const;
export const ALLOWED_EFFORTS = ['low', 'medium', 'high'] as const;
export const BUDGET_MIN = 10_000;
export const BUDGET_MAX = 10_000_000;

export type Feature = 'chat' | 'explain' | 'setup' | 'navigate' | 'results' | 'qc';

export interface AiNotice {
	title: string;
	body: string;
	categories: string[];
}

export interface AiStatus {
	available: boolean;
	enabled: boolean;
	provider: string | null;
	provider_label: string | null;
	reason: string | null;
	consent_required: boolean;
	notice_version: number;
	notice: AiNotice;
	previews_enabled: boolean;
	used_today: number;
	daily_budget: number;
	kb_version?: string | null;
}

export interface AdminAiSettings {
	enabled: boolean;
	previews_enabled: boolean;
	daily_budget: number;
	model: string;
	effort: string;
}

export interface AdminAiState {
	settings: AdminAiSettings;
	key_configured: boolean;
	key_source: 'env' | 'file' | null;
	provider: string | null;
	provider_label: string | null;
	reason: string | null;
}

export interface UsageRow {
	username: string;
	units: number;
	requests: number;
	data_categories: Record<string, number>;
}

export interface KbParam {
	id: string;
	label: string;
	screen: string;
	control: string;
	type: string;
	default: unknown;
	choices: string[] | null;
	range: number[] | null;
	unit: string;
	plain: string;
	when_to_change: string;
}

export interface KbScreen {
	id: string;
	route: string;
	title: string;
	purpose: string;
	steps: string[];
}

export interface KbControl {
	id: string;
	screen: string;
	label: string;
	anchor: string;
	param_id: string | null;
}

export interface Change {
	param_id: string;
	label: string;
	unit: string;
	condition: string | null;
	from_value: unknown;
	to_value: unknown;
}

export interface NavTarget {
	screen: string;
	control: string | null;
	route: string;
	condition?: string | null;
	base_name?: string | null;
}

export interface RoleValues {
	role: string | null;
	name: string | null;
	useForSegmentation: boolean | null;
	quantify: boolean | null;
	isMitochondrial: boolean | null;
}

export interface RoleChange {
	suffix: string;
	from: RoleValues;
	to: RoleValues;
}

export interface Proposal {
	id: string;
	kind: 'navigate' | 'settings' | 'channel_roles' | 'run' | 'export';
	title: string;
	reason: string;
	session_id: string | null;
	navigate: NavTarget | null;
	changes: Change[] | null;
	channel_roles: RoleChange[] | null;
	run: { action: 'segmentation' | 'quantification'; image_sets: number; notes: string[] } | null;
	export: { format: 'csv' | 'excel' | 'rois' } | null;
}

export interface AppState {
	route: string;
	screen: string | null;
	focused_control: string | null;
}

/** Settings as the pages hold them (the engine re-checks every value). */
export interface UiSnapshot {
	segmentation?: Record<string, unknown>;
	condition_overrides?: Record<string, Record<string, unknown>>;
	quantification?: Record<string, unknown>;
	channel_roles?: Record<string, unknown>[];
	video?: Record<string, unknown>;
	tracking?: Record<string, unknown>;
	training?: Record<string, unknown>;
	nellie?: Record<string, unknown>;
	sabetagal?: Record<string, unknown>;
}

export interface ChatRequest {
	conversation_id: string | null;
	session_id: string | null;
	feature: Feature;
	message: string;
	app_state: AppState;
	ui: UiSnapshot;
}

/** One line of the chat NDJSON stream. */
export type ChatEvent =
	| { type: 'start'; conversation_id: string }
	| { type: 'status'; text: string }
	| { type: 'text'; delta: string }
	| { type: 'retract' }
	| { type: 'proposal'; proposal: Proposal }
	| { type: 'usage'; used_today: number; daily_budget: number }
	| { type: 'done'; stop: string }
	| { type: 'error'; code: string; message: string };

export interface CurrentValue {
	param_id: string;
	condition: string | null;
	value: unknown;
}

export interface ApplyRequest {
	session_id: string | null;
	current: CurrentValue[];
	current_roles?: Record<string, unknown>[] | null;
	force: boolean;
}

export type ProposalOutcome = 'applied' | 'dismissed' | 'stale' | 'failed';
