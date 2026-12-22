<script lang="ts">
  import { X } from '@lucide/svelte'
  import { api, runApi, type DatasetImage, type Project, type Run } from './api'
  import { projectRuns } from './runs.svelte'
  import TrainMonitor from './TrainMonitor.svelte'
  import TrainSetup from './TrainSetup.svelte'
  import { t } from './i18n/index.svelte'

  let {
    project,
    ongotodataset,
    ongotoresults,
  }: { project: Project; ongotodataset: () => void; ongotoresults: (runId: number) => void } = $props()

  // The project itself is a new object each time the list is polled: what depends on it would start anew.
  const projectId = $derived(project.id)
  const runs = $derived(projectRuns.list)
  let images = $state<DatasetImage[] | null>(null)
  let dismissed = $state<number | null>(null) // id of the finished run whose banner was closed

  // The run training now; if none, the next one in the queue.
  const active = $derived(
    runs?.find((r) => r.status === 'running') ?? runs?.find((r) => r.status === 'queued') ?? null,
  )
  const last = $derived(runs?.[0] ?? null)

  const refresh = () => projectRuns.refresh()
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

  let imagesError = $state('')
  loadImages().catch((error) => (imagesError = String(error)))
  const loadError = $derived(imagesError || projectRuns.error)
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
  <!-- Asked for each time the form opens: after a run it starts from that run's settings. -->
  {#await runApi.draft(projectId)}
    <div class="reading muted">{t().common.loading}</div>
  {:then draft}
    <TrainSetup
      {project}
      {images}
      draft={draft.config}
      lastRun={last}
      onstart={refresh}
      {ongotodataset}
      onimageschange={loadImages}
    />
  {:catch error}
    <div class="reading muted">{String(error)}</div>
  {/await}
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
