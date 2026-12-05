import { describe, expect, it } from 'vitest';
import { WORKSPACES, workspaceFor, visibleWorkspaces } from './workspaces';

describe('WORKSPACES', () => {
	it('lists the five primary workspaces with Shift+1…5, then the secondary ones in spec order', () => {
		const primary = WORKSPACES.filter((w) => w.primary);
		expect(primary.map((w) => [w.id, w.label, w.href, w.keys])).toEqual([
			['setup', 'Setup', '/experiment', 'Shift+1'],
			['segment', 'Segment', '/segmentation', 'Shift+2'],
			['edit', 'Edit', '/editor', 'Shift+3'],
			['quantify', 'Quantify', '/quantification', 'Shift+4'],
			['results', 'Results', '/results', 'Shift+5']
		]);
		expect(WORKSPACES.slice(0, 5).every((w) => w.primary)).toBe(true);
		expect(WORKSPACES.filter((w) => !w.primary).map((w) => w.label)).toEqual([
			'Video',
			'Tracking',
			'Training',
			'Heatmaps',
			'SA-β-gal',
			'Nellie',
			'Logs',
			'Admin'
		]);
		expect(WORKSPACES.find((w) => w.id === 'admin')?.adminOnly).toBe(true);
	});

	it('workspaceFor maps /editor?condition=a to edit and /login to null', () => {
		expect(workspaceFor('/editor')?.id).toBe('edit');
		expect(workspaceFor('/editor?condition=a')?.id).toBe('edit');
		expect(workspaceFor('/heatmap')?.id).toBe('heatmaps');
		expect(workspaceFor('/results/')?.id).toBe('results');
		expect(workspaceFor('/login')).toBeNull();
		expect(workspaceFor('/')).toBeNull();
	});

	it('Admin is visible only to admins', () => {
		expect(visibleWorkspaces(false).some((w) => w.id === 'admin')).toBe(false);
		expect(visibleWorkspaces(true).some((w) => w.id === 'admin')).toBe(true);
	});
});
