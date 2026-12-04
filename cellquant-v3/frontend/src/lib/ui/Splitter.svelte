<script lang="ts">
	let {
		orientation,
		value,
		min,
		max,
		label,
		invert = false,
		disabled = false,
		onchange,
		oncommit,
		ontoggle,
		onreset,
		class: klass = '',
		'data-testid': testid
	}: {
		/** 'vertical': a line between columns (moves left and right); 'horizontal': between stacked panels. */
		orientation: 'vertical' | 'horizontal';
		/** The size of the panel this splitter resizes. */
		value: number;
		min: number;
		max: number;
		label: string;
		/** The panel is after the line (right of or below it): moving the line forward shrinks it. */
		invert?: boolean;
		/** Collapsed: no resizing, but Enter still toggles. */
		disabled?: boolean;
		/** While dragging: at most once per animation frame. */
		onchange: (v: number) => void;
		/** On release, and on every resize key. */
		oncommit: (v: number) => void;
		ontoggle?: () => void;
		/** Double-click: back to the default size. */
		onreset?: () => void;
		class?: string;
		'data-testid'?: string;
	} = $props();

	let el: HTMLElement;
	// A drag focuses the splitter (Esc and the arrows need it) but shows no keyboard ring.
	let pointerFocus = $state(false);

	// Removed mid-drag: no frame may run against a detached element.
	$effect(() => () => {
		if (frame !== null) cancelAnimationFrame(frame);
		frame = null;
		drag = null;
	});
	let drag: { start: number; from: number; pointerId: number } | null = null;
	let pending: number | null = null;
	let sent: number | null = null; // the last value onchange had during this drag
	let frame: number | null = null;

	const clamp = (v: number) => Math.round(Math.min(max, Math.max(min, v)));
	const axis = (e: PointerEvent) => (orientation === 'vertical' ? e.clientX : e.clientY);
	const sign = () => (invert ? -1 : 1);

	// The value shown during a drag, written straight to the attribute: the drag never re-renders Svelte.
	function show(v: number) {
		el.setAttribute('aria-valuenow', String(v));
		el.setAttribute('aria-valuetext', `${v} pixels`);
	}

	function flush() {
		frame = null;
		if (pending === null) return;
		show(pending);
		sent = pending;
		onchange(pending);
	}

	function end(commit: boolean) {
		if (!drag) return;
		const d = drag;
		drag = null;
		if (frame !== null) cancelAnimationFrame(frame);
		frame = null;
		el.classList.remove('dragging');
		if (el.hasPointerCapture?.(d.pointerId)) el.releasePointerCapture?.(d.pointerId);
		// A click with no movement changes nothing and saves nothing.
		const moved = pending !== null;
		const final = commit && moved ? pending! : d.from;
		const last = sent ?? d.from;
		pending = sent = null;
		show(final);
		if (final !== last) onchange(final);
		if (commit && moved) oncommit(final);
	}

	function onpointerdown(e: PointerEvent) {
		if (disabled || e.button !== 0 || drag) return; // one pointer drives a drag
		e.preventDefault(); // no text selection, no focus theft by whatever is under the line
		// preventDefault may also stop the browser focusing us; Esc and the arrows need focus.
		pointerFocus = true;
		el.focus({ preventScroll: true });
		// Capture: the drag keeps its events over a WebGL canvas, an iframe, or outside the window.
		el.setPointerCapture?.(e.pointerId);
		drag = { start: axis(e), from: value, pointerId: e.pointerId };
		el.classList.add('dragging');
	}

	function onpointermove(e: PointerEvent) {
		if (!drag || e.pointerId !== drag.pointerId) return;
		pending = clamp(drag.from + sign() * (axis(e) - drag.start));
		frame ??= requestAnimationFrame(flush);
	}

	function onkeydown(e: KeyboardEvent) {
		pointerFocus = false;
		if (e.key === 'Escape' && drag) {
			end(false);
		} else if (e.key === 'Enter') {
			ontoggle?.();
		} else if (!disabled) {
			const fwd = orientation === 'vertical' ? 'ArrowRight' : 'ArrowDown';
			const back = orientation === 'vertical' ? 'ArrowLeft' : 'ArrowUp';
			const step = e.shiftKey ? 50 : 10;
			let next: number | null = null;
			if (e.key === fwd) next = clamp(value + sign() * step);
			else if (e.key === back) next = clamp(value - sign() * step);
			else if (e.key === 'Home') next = min;
			else if (e.key === 'End') next = max;
			if (next === null) return;
			show(next);
			onchange(next);
			oncommit(next);
		} else return;
		e.preventDefault();
		e.stopPropagation();
	}
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
<div
	bind:this={el}
	class="cq-splitter {orientation} {klass}"
	class:disabled
	class:pointer-focus={pointerFocus}
	role="separator"
	tabindex="0"
	aria-orientation={orientation}
	aria-valuenow={value}
	aria-valuemin={min}
	aria-valuemax={max}
	aria-valuetext={disabled ? 'Collapsed' : `${value} pixels`}
	aria-label={label}
	aria-disabled={disabled || undefined}
	data-testid={testid}
	{onpointerdown}
	{onpointermove}
	onpointerup={(e) => e.pointerId === drag?.pointerId && end(true)}
	onlostpointercapture={(e) => e.pointerId === drag?.pointerId && end(true)}
	onpointercancel={(e) => e.pointerId === drag?.pointerId && end(false)}
	ondblclick={() => !disabled && onreset?.()}
	{onkeydown}
	onblur={() => (pointerFocus = false)}
></div>

<style>
	/* A 5 px hit area centred on the dock's 1 px gutter line; the line itself is the gutter. */
	.cq-splitter {
		position: absolute;
		z-index: 2;
		touch-action: none;
		user-select: none;
	}
	.vertical {
		top: 0;
		bottom: 0;
		width: 5px;
		cursor: col-resize;
	}
	.horizontal {
		left: 0;
		right: 0;
		height: 5px;
		cursor: row-resize;
	}
	.disabled {
		cursor: default;
	}
	.cq-splitter::after {
		content: '';
		position: absolute;
		background: transparent;
	}
	.vertical::after {
		top: 0;
		bottom: 0;
		left: 2px;
		width: 1px;
	}
	.horizontal::after {
		left: 0;
		right: 0;
		top: 2px;
		height: 1px;
	}
	.cq-splitter:hover:not(.disabled)::after,
	.cq-splitter:global(.dragging)::after,
	.cq-splitter:focus-visible::after {
		background: var(--cq-sel);
	}
	/* Keyboard focus: the 3 px line plus an outline around the whole hit area. */
	.cq-splitter:focus-visible {
		outline: 1px solid var(--cq-sel);
		outline-offset: 0;
		background: var(--cq-sel-soft);
	}
	.cq-splitter.pointer-focus:focus-visible {
		outline: none;
		background: none;
	}
	.vertical:focus-visible::after {
		left: 1px;
		width: 3px;
	}
	.horizontal:focus-visible::after {
		top: 1px;
		height: 3px;
	}
</style>
