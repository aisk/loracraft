<!-- What a batch is doing right now, in words, and how long it will go on. -->
<script lang="ts">
  import { Square } from '@lucide/svelte'
  import { formatDuration, type GenerationBatch } from './api'
  import { stageOf } from './generation'
  import { t } from './i18n/index.svelte'
  import { waitText } from './waiting'

  let {
    batch,
    stopping,
    stopLabel,
    onstop,
  }: { batch: GenerationBatch; stopping: boolean; stopLabel: string; onstop: () => void } = $props()

  const stage = $derived(stageOf(batch))
  const headline = $derived(t().generate.stage[stopping && stage !== 'queued' ? 'stopping' : stage])
  const detail = $derived.by(() => {
    const m = t().generate
    if (stage === 'queued') return waitText(batch.ahead, batch.project_id)
    if (stage !== 'drawing') return m.loadingNote
    const left = batch.eta_seconds === null ? (batch.num_drawn ? '' : m.firstImage) : m.remaining(formatDuration(batch.eta_seconds))
    return m.drawn(batch.num_drawn, batch.num_images) + (stopping ? '' : left)
  })
</script>

<div class="strip">
  <!-- Only the headline is announced: the figures below it change with every picture. -->
  <span class={['loading', stage === 'drawing' ? 'loading-spinner' : 'loading-ring']} aria-hidden="true"></span>
  <div class="words">
    <strong role="status">{headline}</strong>
    <span class="detail num">{detail}</span>
    <span class="carry-on">{t().generate.carryOn}</span>
  </div>
  <button class="btn btn-sm" disabled={stopping} onclick={onstop}><Square />{stopLabel}</button>
  <div class="track" role="progressbar" aria-valuenow={batch.num_drawn} aria-valuemin="0" aria-valuemax={batch.num_images} aria-label={headline}>
    <div class="fill" style:width="{(batch.num_drawn / batch.num_images) * 100}%"></div>
  </div>
</div>

<style>
  .strip {
    position: relative;
    flex: none;
    display: flex;
    align-items: center;
    gap: var(--space-3);
    padding: var(--space-3) var(--space-4) calc(var(--space-3) + 3px);
    background: var(--surface);
  }
  .loading {
    color: var(--accent);
    flex: none;
  }
  .words {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    column-gap: var(--space-3);
  }
  strong {
    font-family: var(--font-display);
    font-size: 15px;
    font-weight: 650;
  }
  .detail {
    color: var(--text-2);
  }
  .carry-on {
    color: var(--text-3);
    font-size: var(--text-sm);
  }
  .track {
    position: absolute;
    inset: auto 0 0;
    height: 3px;
    background: var(--surface-2);
  }
  .fill {
    height: 100%;
    background: var(--accent);
    transition: width 0.6s ease-out;
  }
</style>
