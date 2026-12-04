<script lang="ts">
  import { X } from '@lucide/svelte'
  import { api, runApi, type DatasetImage, type Project, type Run } from './api'
  import TrainMonitor from './TrainMonitor.svelte'
  import TrainSetup from './TrainSetup.svelte'
  import { t } from './i18n/index.svelte'

  let {
    project,
    ongotodataset,
    ongotoresults,
  }: { project: Project; ongotodataset: () => void; ongotoresults: (runId: number) => void } = $props()

  let runs = $state<Run[] | null>(null)
  let images = $state<DatasetImage[] | null>(null)
  let dismissed = $state<number | null>(null) // id of the finished run whose banner was closed

  // The run training now; if none, the next one in the queue.
  const active = $derived(
    runs?.find((r) => r.status === 'running') ?? runs?.find((r) => r.status === 'queued') ?? null,
  )
  const last = $derived(runs?.[0] ?? null)

  async function refresh() {
    runs = await runApi.list(project.id)
  }
  const loadImages = async () => (images = await api.listImages(project.id))

  let resumeError = $state('')
  async function resume(run: Run) {
    resumeError = ''
    try {
      await runApi.resume(run.id)
      await refresh()
    } catch (error) {
      resumeError = String(error)
    }
  }

  let loadError = $state('')
  refresh().catch((error) => (loadError = String(error)))
  loadImages().catch((error) => (loadError = String(error)))

  // Keep the active run's progress fresh.
  $effect(() => {
    if (!active) return
    const timer = setInterval(() => refresh().catch(() => {}), 2000) // transient; the next tick retries
    return () => clearInterval(timer)
  })
</script>

{#if runs === null || images === null}
  <div class="reading muted">{loadError || t().common.loading}</div>
{:else if active}
  <!-- Keyed: a different run must not inherit the previous one's state, such as a pending stop. -->
  {#key active.id}<TrainMonitor run={active} />{/key}
{:else}
  {#if last && last.id !== dismissed && last.status !== 'queued'}
    <div class="banner" class:failed={last.status === 'failed'}>
      {#if last.status === 'done'}
        <span>{t().train.finished(last.name, last.checkpoints.length)}</span>
        <button class="btn btn-sm btn-primary" onclick={() => ongotoresults(last.id)}>{t().train.pickBest}</button>
      {:else if last.status === 'stopped'}
        <span>{t().train.stopped(last.name, last.checkpoints.length)}</span>
        {#if last.resumable}<button class="btn btn-sm btn-primary" onclick={() => resume(last)}>{t().common.resume}</button>{/if}
        {#if last.checkpoints.length}<button class="btn btn-sm" onclick={() => ongotoresults(last.id)}>{t().train.viewResults}</button>{/if}
      {:else}
        <span>{t().train.failed(last.name, last.progress.error ?? t().train.crashed)}</span>
        {#if last.resumable}<button class="btn btn-sm" onclick={() => resume(last)}>{t().common.resume}</button>{/if}
      {/if}
      <button class="btn btn-sm btn-ghost btn-square" title={t().common.close} onclick={() => (dismissed = last.id)}><X /></button>
    </div>
  {/if}
  {#if resumeError}
    <div class="banner failed"><span>{resumeError}</span></div>
  {/if}
    <TrainSetup
      {project}
      {images}
      lastRun={last}
      onstart={refresh}
      {ongotodataset}
      onimageschange={loadImages}
    />
{/if}

<style>
  .reading {
    padding: var(--space-5);
  }
  .banner {
    display: flex;
    align-items: center;
    gap: var(--space-3);
    margin: var(--space-4) var(--space-5) 0;
    padding: var(--space-2) var(--space-2) var(--space-2) var(--space-4);
    background: var(--accent-bg);
    border-radius: var(--radius-lg);
    flex: none;
  }
  .banner span {
    flex: 1;
    overflow-wrap: anywhere;
  }
  .banner.failed {
    background: color-mix(in srgb, var(--danger) 14%, var(--surface));
  }
</style>
