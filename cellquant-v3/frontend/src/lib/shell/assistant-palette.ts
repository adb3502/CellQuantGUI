/**
 * The palette's assistant entries (spec §8.3, §16):
 * - "Ask the assistant…" (the reserved `assistant` provider, only while the assistant is
 *   available): with text typed, sends it; without, opens the panel with focus in its input.
 * - "Explain this control" (always): the notes of the last parameter control the person used,
 *   in its own Explain popover; works with the assistant off.
 */
import { get } from 'svelte/store';
import { askAssistant, lastControl } from '$lib/ai/assistant';
import { kbParamsLoaded } from '$lib/ai/kb';
import { assistantAvailable, explainOpenFor } from './explain';
import { registerPaletteProvider, type PaletteProvider } from './palette';
import { setAssistantOpen } from './assistant';

export function assistantProvider(): PaletteProvider {
	return {
		id: 'assistant',
		group: 'Assistant',
		order: 5,
		items: (query) => {
			const q = query.trim();
			return [
				{
					id: 'ai:ask',
					title: q ? `Ask the assistant: ${q}` : 'Ask the assistant…',
					group: 'Assistant',
					run: () => {
						if (q) askAssistant(q, 'chat');
						else setAssistantOpen(true, true);
					}
				}
			];
		}
	};
}

/** The control "Explain this control" would explain, with its knowledge-base label. */
export function explainableControl(): { id: string; label: string } | null {
	const id = get(lastControl);
	if (!id) return null;
	const p = get(kbParamsLoaded)?.find((x) => x.control === id);
	return p ? { id, label: p.label } : null;
}

export function explainProvider(): PaletteProvider {
	return {
		id: 'explain',
		group: 'Explain',
		order: 6,
		items: () => {
			const c = explainableControl();
			if (!c) return [];
			return [
				{
					id: 'ai:explain',
					title: `Explain this control: ${c.label}`,
					group: 'Explain',
					run: () => {
						// The palette closes and gives focus back first; then the popover opens.
						setTimeout(() => explainOpenFor.set(c.id), 0);
					}
				}
			];
		}
	};
}

/** Registers both; the assistant provider follows availability. Returns the remover. */
export function registerAssistantProviders(): () => void {
	const offExplain = registerPaletteProvider(explainProvider());
	let offAsk: (() => void) | null = null;
	const offAvail = assistantAvailable.subscribe((a) => {
		if (a && !offAsk) offAsk = registerPaletteProvider(assistantProvider());
		else if (!a && offAsk) {
			offAsk();
			offAsk = null;
		}
	});
	return () => {
		offAvail();
		offAsk?.();
		offExplain();
	};
}
