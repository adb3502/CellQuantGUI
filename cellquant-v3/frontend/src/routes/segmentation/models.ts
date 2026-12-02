/**
 * The segmentation models the app offers: only models that really load.
 *
 * The bundled Cellpose (4.x) has one built-in model, Cellpose-SAM. Older names
 * (Cyto3, Cyto2, Nuclei, TissueNet...) load Cellpose-SAM too, so they are no
 * longer offered; a saved setting that names one still runs, unchanged, and is
 * shown as what it is: "Cellpose-SAM (was: Cyto3)".
 */

export interface ModelOption {
	value: string;
	label: string;
}

export interface CustomModel {
	name: string;
	path: string;
	n_training_images?: number;
}

export const CELLPOSE_SAM = 'cpsam';

const LEGACY_LABELS: Record<string, string> = {
	cyto: 'Cyto',
	cyto2: 'Cyto2',
	cyto3: 'Cyto3',
	nuclei: 'Nuclei',
	tissuenet_cp3: 'TissueNet',
	livecell: 'LiveCell',
	livecell_cp3: 'LiveCell'
};

/** How a model value is shown. */
export function modelLabel(value: string, custom: CustomModel[] = []): string {
	if (!value || value === CELLPOSE_SAM) return 'Cellpose-SAM';
	const own = custom.find((m) => m.name === value);
	if (own) return `${own.name} (fine-tuned)`;
	return `Cellpose-SAM (was: ${LEGACY_LABELS[value] ?? value})`;
}

/**
 * The picker's options: Cellpose-SAM, the lab's fine-tuned models (when they
 * apply), and the saved value itself when it names a model that is not
 * available, so the picker shows what will really run.
 */
export function modelOptions(
	current: string | undefined,
	custom: CustomModel[] = [],
	{ includeCustom = true, globalModel }: { includeCustom?: boolean; globalModel?: string } = {}
): ModelOption[] {
	const options: ModelOption[] = [{ value: CELLPOSE_SAM, label: 'Cellpose-SAM' }];
	if (includeCustom) {
		for (const m of custom) options.push({ value: m.name, label: modelLabel(m.name, custom) });
	}
	// Per condition, a fine-tuned model only loads when it is also the global model
	// (the condition then reuses the global engine).
	const loadable = includeCustom ? custom : custom.filter((m) => m.name === globalModel);
	if (current && !options.some((o) => o.value === current)) {
		options.push({ value: current, label: modelLabel(current, loadable) });
	}
	return options;
}

/**
 * How a base model recorded in a fine-tuned model's metadata is shown. Older
 * metadata recorded the name asked for (e.g. "cyto3"), but fine-tuning loaded
 * Cellpose-SAM: "Cellpose-SAM (recorded as: cyto3)".
 */
export function recordedModelLabel(recorded: string | undefined): string {
	if (!recorded || recorded === CELLPOSE_SAM) return 'Cellpose-SAM';
	if (recorded in LEGACY_LABELS) return `Cellpose-SAM (recorded as: ${recorded})`;
	return recorded;
}

/** The fine-tuned model file to load for a model value, if it is one. */
export function customModelPath(value: string, custom: CustomModel[]): string | null {
	return custom.find((m) => m.name === value)?.path ?? null;
}
