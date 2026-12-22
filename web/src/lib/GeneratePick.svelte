<!-- Which ones are good: the candidates, filling in while they are drawn, to keep or discard. -->
<script lang="ts">
  import { ArrowRight, Check, CircleCheck, Play, Plus, RefreshCw, Trash2, X } from '@lucide/svelte'
  import { tick } from 'svelte'
  import { errorText, generatedFileUrl, generatedThumbUrl, type DatasetImage, type GeneratedImage, type GenerationBatch, type Project } from './api'
  import {
    FILTERS,
    canMark,
    currentBatch,
    isActive,
    markForKey,
    matchesFilter,
    moveInRows,
    nextUndecided,
    promptParts,
    tally,
    type Filter,
    type Mark,
  } from './generation'
  import GenerationProgress from './GenerationProgress.svelte'
  import type { Generations } from './generations.svelte'
  import { t } from './i18n/index.svelte'
  import ImageViewer from './ImageViewer.svelte'

  let {
    project,
    store,
    onadded,
    ongotodataset,
    ongotocontent,
    onprojectsettings,
  }: {
    project: Project
    store: Generations
    onadded: (images: DatasetImage[]) => void
    ongotodataset: () => void
    ongotocontent: () => void
    onprojectsettings: () => void
  } = $props()

  const PENDING_SHOWN = 4 // of the pictures still to come

  let filter = $state<Filter>('all')
  let height = $state(240)
  let error = $state('')
  let busy = $state(false)
  let added = $state<{ added: number; already: number } | null>(null)

  const candidates = $derived(store.candidates ?? [])
  const full = $derived((store.batches ?? []).filter((b) => b.purpose === 'full'))
  const drawing = $derived(currentBatch(full))
  const counts = $derived(tally(candidates, store.redraw))
  const filterCounts = $derived({ ...counts, kept: counts.kept + counts.added })
  const redrawIds = $derived(candidates.filter((image) => store.markOf(image) === 'redraw').map((image) => image.id))

  /** The newest batch first: what was just drawn is what the user is here for. */
  const groups = $derived.by(() => {
    const byBatch = new Map<number, GeneratedImage[]>(full.map((batch) => [batch.id, []]))
    for (const image of candidates) byBatch.get(image.batch_id)?.push(image)
    return full.map((batch) => {
      const images = byBatch.get(batch.id)!
      const ready = images.filter((image) => image.state === 'ready')
      const drawingNow = batch.status === 'running'
      const pending = drawingNow && (filter === 'all' || filter === 'undecided') ? images.filter((image) => image.state === 'pending') : []
      return {
        batch,
        ready,
        shown: ready.filter((image) => matchesFilter(image, filter, store.redraw)),
        pending: pending.slice(0, PENDING_SHOWN),
        failed: images.filter((image) => image.state === 'missing' && image.error),
        missing: images.filter((image) => image.state === 'missing').length,
      }
    })
  })
  const shown = $derived(groups.flatMap((group) => group.shown))
  // A batch without a picture to show still says why it has none, unless a filter asks for something else.
  const visibleGroups = $derived(groups.filter((group) => group.shown.length || group.pending.length || filter === 'all'))

  async function attempt(action: () => Promise<unknown>, conflict?: string) {
    busy = true
    error = ''
    try {
      await action()
    } catch (e) {
      error = errorText(e, conflict)
    } finally {
      busy = false
    }
  }

  // --- The picture in hand, for the keyboard ---

  let grid = $state<HTMLElement>()
  let cursor = $state<number | null>(null)
  let viewing = $state(false)
  const at = $derived(shown.findIndex((image) => image.id === cursor))
  const inHand = $derived(at >= 0 ? shown[at] : null)

  // Start at the first picture without a decision, and never lose the place because it went away.
  let lastAt = 0
  $effect(() => {
    if (at >= 0) {
      lastAt = at
      return
    }
    viewing = false
    const start = cursor === null ? shown.find((image) => canMark(image) && !store.markOf(image)) : shown[Math.min(lastAt, shown.length - 1)]
    cursor = (start ?? shown[0])?.id ?? null
  })

  const cell = (id: number | null) => grid?.querySelector<HTMLElement>(`[data-id="${id}"]`)
  async function goTo(id: number) {
    cursor = id
    await tick()
    if (viewing) cell(id)?.scrollIntoView({ block: 'nearest' })
    else cell(id)?.focus()
  }

  function mark(image: GeneratedImage, wanted: Mark, advance = false) {
    if (!canMark(image)) return
    added = null
    // Found before it changes: a filter may take the picture out of the list.
    let next = image.id
    if (advance && wanted) {
      next = nextUndecided(shown, image.id, store.redraw)
      if (next === image.id && !matchesFilter({ ...image, decision: wanted === 'redraw' ? '' : wanted }, filter, new Set(wanted === 'redraw' ? [image.id] : [])))
        next = shown[at + 1]?.id ?? shown[at - 1]?.id ?? image.id
    }
    store.mark(image, wanted).catch((e) => (error = String(e)))
    if (advance && next !== image.id) goTo(next)
  }
  /** A click on what it already is takes it back. */
  const toggle = (image: GeneratedImage, wanted: Mark) => mark(image, store.markOf(image) === wanted ? '' : wanted)

  function onKeydown(event: KeyboardEvent) {
    const target = event.target as HTMLElement
    if (event.ctrlKey || event.metaKey || event.altKey || target.matches('input:not([type=range]), textarea, select')) return
    // Another dialog, such as the project's settings, has the keyboard.
    if (document.querySelector('dialog[open]') && !viewing) return
    if (inHand) {
      const wanted = markForKey(event.key)
      if (wanted !== null) {
        event.preventDefault()
        if (!event.repeat) mark(inHand, wanted, true)
        return
      }
    }
    if (viewing || !event.key.startsWith('Arrow') || target.matches('input[type=range]')) return
    const cells = [...(grid?.querySelectorAll<HTMLElement>('[data-id]') ?? [])]
    if (!cells.length) return
    event.preventDefault()
    // The first arrow key only shows where the keyboard is.
    const from = grid?.contains(document.activeElement) ? at : -1
    const boxes = cells.map((c) => c.getBoundingClientRect())
    goTo(from < 0 && inHand ? inHand.id : shown[moveInRows(boxes, from, event.key)].id)
  }

  function view(image: GeneratedImage) {
    cursor = image.id
    viewing = true
  }
  async function closeViewer() {
    viewing = false
    await tick()
    cell(cursor)?.focus()
  }

  // --- What to do with them ---

  const add = () =>
    attempt(async () => {
      const result = await store.add()
      added = { added: result.added.length, already: result.already_there.length }
      onadded([...result.added, ...result.already_there])
    })
  const sendRedraw = () => attempt(() => store.sendRedraw(redrawIds), t().generate.redrawBusy)
  const stop = (batch: GenerationBatch) => attempt(() => store.stop(batch))
  const resume = (batch: GenerationBatch) => attempt(() => store.resume(batch))

  function remove(batch: GenerationBatch, images: GeneratedImage[]) {
    const waiting = images.filter((image) => image.decision === 'kept' && image.image_id === null).length
    if (!confirm(t().generate.confirmRemove(images.length, waiting))) return
    attempt(() => store.remove(batch), t().generate.batchBusy)
  }

  const modelName = (path: string | undefined) => path?.split(/[\\/]/).pop()?.replace(/\.safetensors$/, '') ?? ''
  const MARKS = [
    { mark: 'kept', key: 'K', icon: Check },
    { mark: 'discarded', key: 'X', icon: X },
    { mark: 'redraw', key: 'R', icon: RefreshCw },
  ] as const
  const actionText = (wanted: (typeof MARKS)[number]['mark']) =>
    ({ kept: t().generate.keep, discarded: t().generate.discard, redraw: t().generate.redraw })[wanted]
</script>

<svelte:window onkeydown={onKeydown} />

{#snippet markButtons(image: GeneratedImage, size: string, withKeys: boolean)}
  {#each MARKS as one (one.mark)}
    {@const Icon = one.icon}
    <button
      class={['btn', size, store.markOf(image) === one.mark && (one.mark === 'kept' ? 'btn-primary' : 'btn-active')]}
      title={withKeys ? undefined : `${actionText(one.mark)} (${one.key})`}
      aria-pressed={store.markOf(image) === one.mark}
      tabindex={withKeys ? 0 : -1}
      onclick={() => toggle(image, one.mark)}
    >
      <Icon />{#if withKeys}{actionText(one.mark)}<kbd class="kbd kbd-xs">{one.key}</kbd>{/if}
    </button>
  {/each}
{/snippet}

{#if drawing}
  <GenerationProgress batch={drawing} stopping={store.stopping.has(drawing.id)} stopLabel={drawing.status === 'queued' ? t().generate.stopTrial : t().generate.stop} onstop={() => stop(drawing)} />
{/if}

{#if store.candidates === null}
  <p class="reading muted">{store.error ? '' : t().common.loading}</p>
{:else if !full.length}
  <div class="empty">
    <h3>{t().generate.pickEmptyTitle}</h3>
    <p class="muted">{t().generate.pickEmptyBody}</p>
    <button class="btn btn-primary" onclick={ongotocontent}>{t().generate.pickEmptyAction}</button>
  </div>
{:else}
  <div class="toolbar">
    <div class="filters">
      {#each FILTERS as one (one)}
        <button class={['btn btn-sm', filter === one ? 'btn-soft btn-primary' : 'btn-ghost']} aria-pressed={filter === one} onclick={() => (filter = one)}>
          {t().generate.filters[one]}<span class="num count">{filterCounts[one]}</span>
        </button>
      {/each}
    </div>
    <span class="spacer"></span>
    <input class="range range-xs size" type="range" min="140" max="480" step="20" bind:value={height} title={t().dataset.thumbSize} aria-label={t().dataset.thumbSize} />
    {#if redrawIds.length}
      <button class="btn btn-sm btn-soft" title={t().generate.sendRedrawTitle} disabled={busy} onclick={sendRedraw}><RefreshCw />{t().generate.sendRedraw(redrawIds.length)}</button>
    {/if}
    <button class="btn btn-sm btn-primary" disabled={busy || !counts.kept} onclick={add}>
      <Plus />{counts.kept ? t().generate.add(counts.kept) : t().generate.addNone}
    </button>
  </div>

  {#if error}<p class="message failure">{error}</p>{/if}
  {#if added}
    <div class="message done" role="status">
      <CircleCheck />
      <p><strong>{t().generate.added(added.added, added.already)}</strong> {t().generate.addedAdvice}</p>
      <button class="btn btn-sm btn-primary" onclick={ongotodataset}>{t().generate.gotoDataset}<ArrowRight /></button>
      <button class="btn btn-sm btn-ghost btn-square" title={t().common.close} onclick={() => (added = null)}><X /></button>
    </div>
  {:else if counts.kept && !project.trigger}
    <p class="message">
      <span class="warn">{t().generate.noTriggerAdd}</span>
      <button class="link link-primary" onclick={onprojectsettings}>{t().generate.setTrigger}</button>
    </p>
  {/if}

  <div class="groups" bind:this={grid} style:--row="{height}px">
    {#each visibleGroups as group (group.batch.id)}
      {@const batch = group.batch}
      <section>
        <header>
          <p class="which" title={batch.request.styles[0]}>
            <strong>{[batch.request.source?.base_model, ...(batch.request.source?.loras ?? []).map((lora) => lora.path)].map(modelName).join(' + ')}</strong>
            <span class="mono">{batch.request.styles[0]}</span>
          </p>
          <span class="muted num state">
            {#if isActive(batch)}
              {batch.status === 'queued' ? t().generate.queued : t().generate.drawing(batch.num_drawn, batch.num_images)}
            {:else if batch.status === 'failed'}
              {t().generate.failedAt(batch.num_drawn, batch.num_images)}
            {:else if group.missing && !group.failed.length}
              {t().generate.stoppedAt(batch.num_drawn, batch.num_images)}
            {:else}
              {t().generate.batchCount(batch.num_drawn)}
            {/if}
          </span>
          {#if isActive(batch) && batch.id !== drawing?.id}
            <button class="btn btn-xs btn-soft" disabled={store.stopping.has(batch.id)} onclick={() => stop(batch)}>{t().generate.stopTrial}</button>
          {:else if batch.resumable}
            <button class="btn btn-xs btn-soft" disabled={busy} onclick={() => resume(batch)}>
              <Play />{batch.status === 'failed' || group.failed.length ? t().generate.retry(group.missing) : t().generate.resume(group.missing)}
            </button>
          {/if}
          {#if !isActive(batch)}
            <button class="btn btn-xs btn-ghost btn-square" title={t().generate.removeBatch} disabled={busy} onclick={() => remove(batch, group.ready)}><Trash2 /></button>
          {/if}
        </header>
        {#if batch.status === 'failed'}
          <p class="why">{batch.error ?? t().generate.crashed(batch.directory)}</p>
        {:else if group.failed.length}
          <p class="why">{t().generate.someMissing(group.failed.length)}{t().common.comma}{group.failed[0].error}</p>
        {/if}

        {#if group.shown.length || group.pending.length}
          <div class="pictures">
            {#each group.shown as image (image.id)}
              {@const now = store.markOf(image)}
              <div class={['cell', image.image_id !== null ? 'added' : now]} style:--ratio={image.width / image.height}>
                <button
                  class="picture"
                  data-id={image.id}
                  tabindex={cursor === image.id ? 0 : -1}
                  aria-label={`${t().generate.view}${t().common.comma}${image.content}`}
                  aria-keyshortcuts="K X R U"
                  title={image.content}
                  onfocus={() => { if (!viewing) cursor = image.id /* a closing viewer gives the focus back to where it was opened */ }}
                  onclick={() => view(image)}
                >
                  <img src={height > 300 ? generatedFileUrl(image.id) : generatedThumbUrl(image.id)} alt="" loading="lazy" draggable="false" />
                </button>
                {#if image.image_id !== null}
                  <span class="badge-mark"><CircleCheck />{t().generate.mark.added}</span>
                {:else}
                  {#if now}<span class="badge-mark">{#if now === 'kept'}<Check />{/if}{t().generate.mark[now]}</span>{/if}
                  <div class="actions">{@render markButtons(image, 'btn-sm btn-square', false)}</div>
                {/if}
              </div>
            {/each}
            {#each group.pending as image, index (image.id)}
              <div class="cell pending" style:--ratio={image.width / image.height}>
                {#if index === 0 && batch.phase === 'drawing'}<span class="loading loading-spinner"></span>{/if}
              </div>
            {/each}
          </div>
        {/if}
      </section>
    {:else}
      <p class="reading muted">{t().generate.noFilterMatch}</p>
    {/each}
    {#if filter !== 'all' && visibleGroups.length && !shown.length}<p class="reading muted">{t().generate.noFilterMatch}</p>{/if}
  </div>

  {#if shown.length}
    <footer>
      <span><kbd class="kbd kbd-sm">←</kbd><kbd class="kbd kbd-sm">→</kbd>{t().generate.keys.move}</span>
      {#each MARKS as one (one.mark)}<span><kbd class="kbd kbd-sm">{one.key}</kbd>{actionText(one.mark)}</span>{/each}
      <span><kbd class="kbd kbd-sm">U</kbd>{t().generate.keys.undo}</span>
      <span><kbd class="kbd kbd-sm">Enter</kbd>{t().generate.keys.view}</span>
    </footer>
  {/if}
{/if}

{#if viewing && inHand}
  <ImageViewer
    src={generatedFileUrl(inHand.id)}
    alt={inHand.content}
    index={at}
    total={shown.length}
    onmove={(index) => goTo(shown[index].id)}
    onclose={closeViewer}
  >
    {#if inHand.image_id !== null}
      <p class="in-dataset"><CircleCheck />{t().generate.mark.added}</p>
    {:else}
      <div class="viewer-marks">{@render markButtons(inHand, '', true)}</div>
    {/if}
    <h4>{t().generate.captionLine}</h4>
    <p class="mono">{#if project.trigger}<b>{project.trigger}</b>{', '}{/if}{inHand.caption}</p>
    <h4>{t().generate.promptLine}</h4>
    <p class="mono">
      {#each promptParts(inHand.style ? `${inHand.style}, ${inHand.content}` : inHand.content, inHand.caption) as part, i (i)}{i
          ? ', '
          : ''}<span class:left-out={part.leftOut}>{part.text}</span>{/each}
    </p>
    <p class="viewer-keys muted">
      <kbd class="kbd kbd-xs">←</kbd> <kbd class="kbd kbd-xs">→</kbd> {t().generate.keys.move}
      <kbd class="kbd kbd-xs">U</kbd> {t().generate.keys.undo}
      <kbd class="kbd kbd-xs">Esc</kbd> {t().generate.keys.close}
    </p>
  </ImageViewer>
{/if}

<style>
  .reading {
    padding: var(--space-5);
  }
  .empty {
    margin: auto;
    max-width: 480px;
    padding: var(--space-5);
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: var(--space-3);
    text-align: center;
  }
  .empty h3 {
    font-size: var(--text-xl);
  }

  .toolbar {
    flex: none;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
    padding: 10px var(--space-4);
  }
  .filters {
    display: flex;
    gap: 2px;
  }
  .count {
    opacity: 0.7;
    font-weight: 450;
  }
  .spacer {
    flex: 1;
  }
  .size {
    width: 96px;
  }

  @container generate (max-width: 760px) {
    .size {
      display: none;
    }
  }

  .message {
    flex: none;
    display: flex;
    align-items: center;
    gap: var(--space-3);
    margin: 0 var(--space-4) var(--space-2);
    padding: var(--space-2) var(--space-3);
    border-radius: var(--radius-lg);
    background: var(--surface);
    font-size: var(--text-sm);
    line-height: 1.6;
  }
  .message p {
    flex: 1;
    color: var(--text-2);
  }
  .message strong {
    color: var(--text);
  }
  .message.failure {
    background: color-mix(in srgb, var(--danger) 14%, var(--surface));
    overflow-wrap: anywhere;
  }
  .message.done {
    background: color-mix(in oklab, var(--ok) 12%, var(--surface));
  }
  .message.done > :global(svg) {
    width: 18px;
    height: 18px;
    flex: none;
    color: var(--ok);
  }
  .warn {
    color: var(--warn);
  }

  .groups {
    flex: 1;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: var(--space-5);
    padding: var(--space-1) var(--space-4) var(--space-5);
  }
  section header {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    min-height: 1.75rem;
    margin-bottom: var(--space-2);
  }
  .which {
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .which .mono {
    margin-left: var(--space-2);
    color: var(--text-3);
  }
  .state {
    font-size: var(--text-sm);
    white-space: nowrap;
  }
  .mono {
    font-family: var(--font-mono);
    font-size: var(--text-sm);
  }
  .left-out {
    color: var(--accent);
  }
  .mono b {
    color: var(--accent);
    font-weight: 600;
  }
  .why {
    margin-bottom: var(--space-2);
    color: var(--danger);
    font-size: var(--text-sm);
    overflow-wrap: anywhere;
  }

  /* Rows of one height, each picture in its own shape: nothing is cropped, so it can be judged. */
  .pictures {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
  }
  .cell {
    position: relative;
    height: var(--row);
    max-width: 100%;
    aspect-ratio: var(--ratio);
    border-radius: var(--radius);
    outline: 2px solid transparent;
    outline-offset: 2px;
    transition: outline-color 0.1s;
  }
  .picture {
    display: block;
    width: 100%;
    height: 100%;
    border-radius: inherit;
    overflow: hidden;
    background: var(--surface-2);
    cursor: zoom-in;
    outline: none;
    scroll-margin: var(--space-3);
  }
  .picture img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: opacity 0.12s;
  }
  .cell:hover {
    outline-color: var(--border-strong);
  }
  .cell.kept {
    outline-color: var(--accent);
  }
  .cell.discarded img,
  .cell.redraw img {
    opacity: 0.28;
  }
  .cell.added img {
    opacity: 0.6;
  }
  /* Where the keyboard is: told apart from "kept" by a ring of its own. */
  .cell:has(.picture:focus-visible) {
    outline: 3px solid var(--text);
  }
  .cell.pending {
    display: grid;
    place-items: center;
    outline: none;
    border: 1px dashed var(--border-strong);
    color: var(--text-3);
  }
  .badge-mark {
    position: absolute;
    top: 6px;
    left: 6px;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 1px 7px;
    border-radius: 5px;
    background: var(--surface);
    color: var(--text);
    font-size: var(--text-xs);
    font-weight: 600;
    pointer-events: none;
  }
  .badge-mark :global(svg) {
    width: 12px;
    height: 12px;
    stroke-width: 3;
  }
  .kept .badge-mark {
    background: var(--accent);
    color: var(--color-primary-content);
  }
  .added .badge-mark :global(svg) {
    color: var(--ok);
  }
  .actions {
    position: absolute;
    inset: auto 0 6px;
    display: flex;
    justify-content: center;
    gap: 4px;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.1s;
  }
  .cell:hover .actions {
    opacity: 1;
    pointer-events: auto;
  }
  /* No hovering on a touch screen. */
  @media (hover: none) {
    .actions {
      opacity: 1;
      pointer-events: auto;
    }
  }

  footer {
    flex: none;
    display: flex;
    flex-wrap: wrap;
    gap: 4px var(--space-4);
    padding: var(--space-2) var(--space-4);
    background: var(--surface);
    border-top: 1px solid var(--border);
    font-size: var(--text-sm);
    color: var(--text-2);
  }
  footer span {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  footer .kbd + .kbd {
    margin-left: -3px;
  }

  .viewer-marks {
    display: grid;
    gap: var(--space-2);
  }
  .viewer-marks :global(.btn) {
    justify-content: flex-start;
  }
  .viewer-marks .kbd {
    margin-left: auto;
    color: var(--text-2);
    background: var(--surface);
  }
  .in-dataset {
    display: flex;
    align-items: center;
    gap: 6px;
    color: var(--ok);
    font-weight: 550;
  }
  .in-dataset :global(svg) {
    width: 16px;
    height: 16px;
  }
  .viewer-keys {
    margin-top: auto;
    font-size: var(--text-sm);
  }
</style>
