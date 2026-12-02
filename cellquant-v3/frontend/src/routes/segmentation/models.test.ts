import { describe, expect, it } from 'vitest';
import { customModelPath, modelLabel, modelOptions, recordedModelLabel } from './models';

const custom = [{ name: 'senescent_v2', path: 'C:\\Users\\Saini Lab\\.cellquant\\models\\senescent_v2\\model' }];

describe('segmentation model picker', () => {
	it('offers only Cellpose-SAM and the lab fine-tuned models', () => {
		expect(modelOptions('cpsam', custom)).toEqual([
			{ value: 'cpsam', label: 'Cellpose-SAM' },
			{ value: 'senescent_v2', label: 'senescent_v2 (fine-tuned)' }
		]);
	});

	it('shows a saved legacy model as what really runs, without changing it', () => {
		const opts = modelOptions('cyto3', custom);
		expect(opts.map((o) => o.value)).toEqual(['cpsam', 'senescent_v2', 'cyto3']);
		expect(opts[2].label).toBe('Cellpose-SAM (was: Cyto3)');
		expect(modelLabel('nuclei')).toBe('Cellpose-SAM (was: Nuclei)');
		expect(modelLabel('tissuenet_cp3')).toBe('Cellpose-SAM (was: TissueNet)');
	});

	it('per-condition choices leave out fine-tuned models (they would not load there)', () => {
		const opts = modelOptions('senescent_v2', custom, { includeCustom: false });
		expect(opts).toEqual([
			{ value: 'cpsam', label: 'Cellpose-SAM' },
			{ value: 'senescent_v2', label: 'Cellpose-SAM (was: senescent_v2)' }
		]);
	});

	it('a per-condition override equal to the global fine-tuned model is shown as that model (it runs the global engine)', () => {
		const opts = modelOptions('senescent_v2', custom, { includeCustom: false, globalModel: 'senescent_v2' });
		expect(opts).toEqual([
			{ value: 'cpsam', label: 'Cellpose-SAM' },
			{ value: 'senescent_v2', label: 'senescent_v2 (fine-tuned)' }
		]);
	});

	it('shows the base model of an older fine-tuned model as what really trained it', () => {
		expect(recordedModelLabel('cyto3')).toBe('Cellpose-SAM (recorded as: cyto3)');
		expect(recordedModelLabel('nuclei')).toBe('Cellpose-SAM (recorded as: nuclei)');
		expect(recordedModelLabel('cpsam')).toBe('Cellpose-SAM');
	});

	it('sends the model file for a fine-tuned model only', () => {
		expect(customModelPath('senescent_v2', custom)).toBe(custom[0].path);
		expect(customModelPath('cpsam', custom)).toBeNull();
	});
});
