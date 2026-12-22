<!--
  One picture as large as the window allows, or at its real size, beside what there is to say about
  it. Arrow keys go through the others; Escape closes.
-->
<script lang="ts">
  import { ChevronLeft, ChevronRight, X } from '@lucide/svelte'
  import type { Snippet } from 'svelte'
  import { t } from './i18n/index.svelte'

  let {
    src,
    alt,
    index,
    total,
    onmove,
    onclose,
    children,
  }: {
    src: string
    alt: string
    index: number
    total: number
    onmove: (index: number) => void
    onclose: () => void
    children: Snippet
  } = $props()

  let dialog: HTMLDialogElement
  let actualSize = $state(false)
  $effect(() => dialog.showModal())

  function move(by: number) {
    if (index + by >= 0 && index + by < total) onmove(index + by)
  }

  function onKeydown(event: KeyboardEvent) {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') move(-1)
    else if (event.key === 'ArrowRight' || event.key === 'ArrowDown') move(1)
    else return
    event.preventDefault()
    event.stopPropagation()
  }
</script>

<!-- The focus starts on the dialog itself, so that no button is lit up and Enter does nothing by surprise. -->
<!-- svelte-ignore a11y_no_noninteractive_element_interactions, a11y_autofocus, a11y_no_noninteractive_tabindex -->
<dialog bind:this={dialog} autofocus tabindex="-1" {onclose} onkeydown={onKeydown} aria-label={alt}>
  <div class="stage" class:actual={actualSize}>
    <button class="picture" title={actualSize ? t().generate.viewer.fit : t().generate.viewer.actual} onclick={() => (actualSize = !actualSize)}>
      <img {src} {alt} />
    </button>
  </div>
  <aside>
    <div class="bar">
      <button class="btn btn-sm btn-square" title={t().generate.viewer.previous} disabled={index === 0} onclick={() => move(-1)}><ChevronLeft /></button>
      <span class="num">{t().generate.viewer.position(index + 1, total)}</span>
      <button class="btn btn-sm btn-square" title={t().generate.viewer.next} disabled={index === total - 1} onclick={() => move(1)}><ChevronRight /></button>
      <span class="spacer"></span>
      <button class="btn btn-sm btn-ghost btn-square" title={t().common.close} onclick={() => dialog.close()}><X /></button>
    </div>
    {@render children()}
  </aside>
</dialog>

<style>
  dialog {
    width: 100vw;
    height: 100vh;
    max-width: none;
    max-height: none;
    margin: 0;
    padding: 0;
    border: none;
    outline: none;
    background: var(--bg);
    color: var(--text);
  }
  dialog[open] {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 300px;
  }
  .stage {
    min-width: 0;
    height: 100vh;
    display: flex;
    overflow: auto;
  }
  .picture {
    margin: auto;
    cursor: zoom-in;
  }
  .stage:not(.actual) .picture {
    height: 100%;
    display: flex;
    align-items: center;
    padding: var(--space-4);
  }
  .actual .picture {
    cursor: zoom-out;
    flex: none;
  }
  .picture:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: -4px;
  }
  img {
    display: block;
    max-width: 100%;
    max-height: 100%;
    border-radius: var(--radius);
  }
  .actual img {
    max-width: none;
    max-height: none;
    border-radius: 0;
  }
  aside {
    display: flex;
    flex-direction: column;
    gap: var(--space-3);
    padding: var(--space-4);
    background: var(--surface);
    border-left: 1px solid var(--border);
    overflow-y: auto;
  }
  .bar {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .spacer {
    flex: 1;
  }
  aside :global(h4) {
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--text-2);
    margin-bottom: calc(-1 * var(--space-2));
  }
  aside :global(p) {
    line-height: 1.6;
    overflow-wrap: anywhere;
  }
  @media (max-width: 760px) {
    dialog[open] {
      grid-template: minmax(0, 1fr) auto / minmax(0, 1fr);
    }
    .stage {
      height: auto;
    }
    aside {
      max-height: 45vh;
      border-left: none;
      border-top: 1px solid var(--border);
    }
  }
</style>
