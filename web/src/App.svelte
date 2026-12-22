<script lang="ts">
  import { Check, ChevronRight, Languages, Moon, Plus, Settings, SlidersHorizontal, Sun } from '@lucide/svelte'
  import { api, thumbUrl, type Project } from './lib/api'
  import DatasetView from './lib/DatasetView.svelte'
  import { GENERATE_STEPS, type GenerateStep } from './lib/generation'
  import { GUIDES, countRange } from './lib/guidance'
  import { LOCALES, getLocale, setLocale, t, type Locale } from './lib/i18n/index.svelte'
  import NewProjectDialog from './lib/NewProjectDialog.svelte'
  import ResultsView from './lib/ResultsView.svelte'
  import { projectRuns } from './lib/runs.svelte'
  import SettingsDialog from './lib/SettingsDialog.svelte'
  import TrainView from './lib/TrainView.svelte'

  type TabId = 'dataset' | 'train' | 'results'
  const TAB_IDS: TabId[] = ['dataset', 'train', 'results']

  let projects = $state<Project[]>([])
  // The open project and tab, and the question of the generation panel, live in the URL hash, so a reload lands in the same place.
  const fromHash = new URLSearchParams(location.hash.slice(1))
  let currentId = $state<number | null>(Number(fromHash.get('project')) || null)
  let tab = $state<TabId>(TAB_IDS.find((t) => t === fromHash.get('tab')) ?? 'dataset')
  let generating = $state<GenerateStep | null>(GENERATE_STEPS.find((s) => s === fromHash.get('generate')) ?? null)
  $effect(() => {
    if (currentId !== null) history.replaceState(null, '', `#project=${currentId}&tab=${tab}${generating ? `&generate=${generating}` : ''}`)
  })
  let showNewProject = $state(false)
  let showEditProject = $state(false)
  let showSettings = $state(false)
  let loadError = $state('')
  let focusRunId = $state<number | null>(null)

  let theme = $state(readTheme())
  function readTheme(): 'darkroom' | 'daylight' {
    try {
      return localStorage.getItem('theme') === 'daylight' ? 'daylight' : 'darkroom'
    } catch {
      return 'darkroom'
    }
  }
  $effect(() => {
    document.documentElement.dataset.theme = theme
    try {
      localStorage.setItem('theme', theme)
    } catch {
      // Private mode: the choice just does not persist.
    }
  })

  const current = $derived(projects.find((p) => p.id === currentId) ?? null)
  const runs = $derived(projectRuns.list ?? []) // of the open project, newest first
  const activeRun = $derived(runs.find((r) => r.status === 'queued' || r.status === 'running') ?? null)

  // Who else has the GPU: what this project starts now waits for them.
  const gpuUser = $derived.by(() => {
    const busy = projects.find((p) => p.id !== currentId && (p.active_runs || p.active_generations))
    return busy ? { kind: busy.active_runs ? ('training' as const) : ('generation' as const), project: busy.name } : null
  })

  function openProject(id: number) {
    if (id === currentId) return
    currentId = id
    generating = null // the panel was about the other one
  }

  async function refreshProjects() {
    try {
      projects = await api.listProjects()
      loadError = ''
      if (currentId === null || !projects.some((p) => p.id === currentId)) {
        currentId = projects[0]?.id ?? null
        generating = null
      }
    } catch (error) {
      loadError = String(error)
    }
  }
  refreshProjects()

  // The workflow bar shows where the project stands, so its figures are kept fresh.
  $effect(() => projectRuns.watch(currentId))
  $effect(() => {
    const timer = setInterval(refreshProjects, 4000)
    return () => clearInterval(timer)
  })

  const steps = $derived.by(() => {
    if (!current) return []
    const count = current.image_count ?? 0
    const uncaptioned = current.uncaptioned_count ?? 0
    const finished = runs.filter((r) => r.checkpoints.length > 0)

    const m = t().app
    let train = m.neverTrained
    if (activeRun) {
      const p = activeRun.progress
      train =
        activeRun.status === 'queued'
          ? m.queued
          : p.total_steps && p.step
            ? m.trainingPercent(Math.round((p.step / p.total_steps) * 100))
            : m.preparing
    } else if (runs[0]) {
      train = { done: m.lastDone, stopped: m.lastStopped, failed: m.lastFailed, queued: '', running: '' }[runs[0].status]
    }

    return [
      {
        id: 'dataset' as TabId,
        label: m.stages.dataset,
        status: current.active_generations
          ? m.datasetDrawing(count)
          : count
            ? m.datasetCount(count, uncaptioned, count < GUIDES[current.kind].min)
            : m.datasetEmpty(countRange(current.kind)),
        done: count >= GUIDES[current.kind].min && uncaptioned === 0,
        live: !!current.active_generations,
      },
      { id: 'train' as TabId, label: m.stages.train, status: train, done: finished.length > 0 && !activeRun, live: !!activeRun },
      {
        id: 'results' as TabId,
        label: m.stages.results,
        status: !finished.length
          ? m.resultsNone
          : runs.some((r) => r.best_checkpoint)
            ? m.resultsPicked(finished.length)
            : m.resultsWaiting(finished.length),
        done: runs.some((r) => r.best_checkpoint),
        live: false,
      },
    ]
  })
</script>

<div class="shell">
  <aside>
    <div class="brand">
      <span class="mark" aria-hidden="true"></span>
      <span class="word">LoraCraft</span>
    </div>

    <div class="section-head">
      <span class="label-quiet">{t().app.projects}</span>
      <button class="btn btn-ghost btn-xs btn-square" title={t().app.newProject} onclick={() => (showNewProject = true)}>
        <Plus />
      </button>
    </div>
    <div class="projects">
      {#each projects as project (project.id)}
        <button class="project" class:active={project.id === currentId} onclick={() => openProject(project.id)}>
          {#if project.cover_image_id}
            <img src={thumbUrl(project.cover_image_id)} alt="" />
          {:else}
            <span class="cover-empty"></span>
          {/if}
          <span class="text">
            <span class="name">{project.name}</span>
            <span class="meta num">{t().app.projectMeta(t().common.kinds[project.kind], project.image_count ?? 0)}</span>
          </span>
          {#if project.active_runs || project.active_generations}
            <span class="live-dot" title={project.active_runs ? t().app.training : t().app.drawing}></span>
          {/if}
        </button>
      {:else}
        <p class="empty muted">{t().app.noProjects}</p>
      {/each}
    </div>

    <div class="foot">
      <button class="btn btn-ghost btn-sm" onclick={() => (showSettings = true)}><Settings />{t().app.settings}</button>
      <span class="spacer"></span>
      <label class="language" title={t().common.language}>
        <Languages />
        <select
          aria-label={t().common.language}
          value={getLocale()}
          onchange={(e) => setLocale(e.currentTarget.value as Locale)}
        >
          {#each LOCALES as locale (locale.id)}<option value={locale.id}>{locale.name}</option>{/each}
        </select>
      </label>
      <button
        class="btn btn-ghost btn-sm btn-square"
        title={theme === 'darkroom' ? t().app.toLight : t().app.toDark}
        onclick={() => (theme = theme === 'darkroom' ? 'daylight' : 'darkroom')}
      >
        {#if theme === 'darkroom'}<Sun />{:else}<Moon />{/if}
      </button>
    </div>
  </aside>

  <main>
    {#if loadError}
      <div class="center">
        <p>{t().app.backendDown(loadError)}</p>
        <button class="btn" onclick={refreshProjects}>{t().app.retry}</button>
      </div>
    {:else if current}
      <header>
        <div class="title">
          <h1>{current.name}</h1>
          <span class="badge badge-soft badge-sm">{t().common.kinds[current.kind]}</span>
          {#if current.trigger}<code class="trigger" title={t().app.trigger}>{current.trigger}</code>{/if}
          <button class="btn btn-ghost btn-xs" onclick={() => (showEditProject = true)}>
            <SlidersHorizontal />{t().app.projectSettings}
          </button>
        </div>

        <!-- The three stages of making a LoRA, each saying where this project stands. -->
        <nav aria-label={t().app.workflow}>
          {#each steps as step, index (step.id)}
            {#if index}<ChevronRight class="arrow" aria-hidden="true" />{/if}
            <button class="stage" class:active={tab === step.id} aria-current={tab === step.id} onclick={() => (tab = step.id)}>
              <span class="bullet" class:done={step.done} class:live={step.live}>
                {#if step.done && !step.live}<Check />{:else}{index + 1}{/if}
              </span>
              <span class="text">
                <span class="stage-name">{step.label}</span>
                <span class="stage-status num">{step.status}</span>
              </span>
            </button>
          {/each}
        </nav>
      </header>

      {#if tab === 'dataset'}
        {#key current.id}
          <DatasetView
            project={current}
            {gpuUser}
            bind:generating
            onchange={refreshProjects}
            onprojectsettings={() => (showEditProject = true)}
          />
        {/key}
      {:else if tab === 'train'}
        {#key current.id}
          <TrainView
            project={current}
            ongotodataset={() => (tab = 'dataset')}
            ongotoresults={(runId) => ((focusRunId = runId), (tab = 'results'))}
          />
        {/key}
      {:else}
        {#key current.id}
          <ResultsView project={current} {focusRunId} ongototrain={() => (tab = 'train')} />
        {/key}
      {/if}
    {:else}
      <div class="center welcome">
        <span class="mark big" aria-hidden="true"></span>
        <h1>{t().app.welcomeTitle}</h1>
        <p class="muted">{t().app.welcomeBody}</p>
        <button class="btn btn-primary btn-lg" onclick={() => (showNewProject = true)}><Plus />{t().app.newProject}</button>
      </div>
    {/if}
  </main>
</div>

{#if showNewProject}
  <NewProjectDialog
    onclose={() => (showNewProject = false)}
    onsave={async (project) => {
      showNewProject = false
      await refreshProjects()
      openProject(project.id)
      tab = 'dataset'
    }}
  />
{/if}

{#if showEditProject && current}
  <NewProjectDialog
    project={current}
    onclose={() => (showEditProject = false)}
    onsave={async () => {
      showEditProject = false
      await refreshProjects()
    }}
    ondelete={async () => {
      showEditProject = false
      currentId = null
      generating = null
      await refreshProjects()
    }}
  />
{/if}

{#if showSettings}
  <SettingsDialog onclose={() => (showSettings = false)} />
{/if}

<style>
  .shell {
    display: grid;
    grid-template-columns: 232px 1fr;
    height: 100%;
  }

  aside {
    display: flex;
    flex-direction: column;
    padding: var(--space-4) var(--space-3) var(--space-3);
    background: var(--bg);
    border-right: 1px solid var(--border);
    min-height: 0;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0 var(--space-2) var(--space-5);
  }
  /* The mark: a safelight, the one lamp you may leave on while an image develops. */
  .mark {
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow:
      0 0 0 4px color-mix(in oklab, var(--accent) 22%, transparent),
      0 0 18px color-mix(in oklab, var(--accent) 60%, transparent);
  }
  .mark.big {
    width: 28px;
    height: 28px;
    box-shadow:
      0 0 0 8px color-mix(in oklab, var(--accent) 18%, transparent),
      0 0 60px color-mix(in oklab, var(--accent) 70%, transparent);
    margin-bottom: var(--space-4);
  }
  .word {
    font-family: var(--font-display);
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 var(--space-1) var(--space-1) var(--space-2);
  }
  .projects {
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 2px;
    overflow-y: auto;
    min-height: 0;
  }
  .project {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 6px var(--space-2);
    border-radius: var(--radius);
    text-align: left;
    transition: background 0.12s;
  }
  .project:hover {
    background: var(--surface);
  }
  .project.active {
    background: var(--surface-2);
  }
  .project img,
  .cover-empty {
    width: 36px;
    height: 36px;
    border-radius: 6px;
    object-fit: cover;
    flex: none;
    background: var(--surface-2);
  }
  .cover-empty {
    border: 1px dashed var(--border-strong);
    background: none;
  }
  .project .text {
    display: flex;
    flex-direction: column;
    min-width: 0;
    flex: 1;
  }
  .project .name {
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .project .meta {
    font-size: var(--text-xs);
    color: var(--text-3);
  }
  .live-dot,
  .bullet.live {
    animation: pulse 1.6s ease-in-out infinite;
  }
  .live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--accent);
    flex: none;
  }
  @keyframes pulse {
    50% {
      box-shadow: 0 0 0 5px color-mix(in oklab, var(--accent) 25%, transparent);
    }
  }
  .empty {
    padding: var(--space-2);
    font-size: var(--text-sm);
  }
  .foot {
    display: flex;
    align-items: center;
    gap: var(--space-1);
    padding-top: var(--space-2);
  }
  .spacer {
    flex: 1;
  }
  /* A quiet select that reads like the ghost buttons beside it. */
  .language {
    position: relative;
    display: flex;
    align-items: center;
    gap: 4px;
    height: 2rem;
    padding: 0 6px;
    border-radius: var(--radius);
    color: var(--text-2);
    font-size: var(--text-sm);
  }
  .language:hover {
    background: var(--surface);
    color: var(--text);
  }
  .language :global(svg) {
    width: 15px;
    height: 15px;
    flex: none;
  }
  .language select {
    appearance: none;
    background: none;
    border: none;
    color: inherit;
    font: inherit;
    cursor: pointer;
    outline: none;
  }
  .language:focus-within {
    outline: 2px solid var(--accent);
    outline-offset: -2px;
  }
  .language option {
    background: var(--surface);
    color: var(--text);
  }

  main {
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
    background: var(--surface);
  }
  header {
    flex: none;
    padding: var(--space-4) var(--space-5) 0;
    border-bottom: 1px solid var(--border);
  }
  .title {
    display: flex;
    align-items: center;
    gap: var(--space-3);
  }
  h1 {
    font-size: var(--text-xl);
    line-height: 1.2;
  }
  .trigger {
    font-family: var(--font-mono);
    font-size: var(--text-sm);
    color: var(--accent);
  }

  nav {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    margin-top: var(--space-3);
  }
  nav :global(.arrow) {
    width: 16px;
    height: 16px;
    color: var(--text-3);
    flex: none;
    margin-bottom: 10px;
  }
  .stage {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 6px var(--space-3) 14px var(--space-1);
    border-bottom: 2px solid transparent;
    margin-bottom: -1px;
    text-align: left;
    color: var(--text-2);
    transition: color 0.12s;
  }
  .stage:hover {
    color: var(--text);
  }
  .stage.active {
    color: var(--text);
    border-bottom-color: var(--accent);
  }
  .bullet {
    display: grid;
    place-items: center;
    width: 24px;
    height: 24px;
    border-radius: 50%;
    border: 1.5px solid var(--border-strong);
    font-family: var(--font-display);
    font-size: var(--text-sm);
    font-weight: 700;
    flex: none;
  }
  .stage.active .bullet {
    border-color: var(--accent);
    color: var(--accent);
  }
  .bullet.done {
    border-color: transparent;
    background: color-mix(in oklab, var(--ok) 18%, transparent);
    color: var(--ok);
  }
  .stage.active .bullet.done {
    color: var(--ok);
  }
  .bullet.live {
    border-color: var(--accent);
    background: var(--accent);
    color: var(--color-primary-content);
  }
  .stage.active .bullet.live {
    color: var(--color-primary-content);
  }
  .bullet :global(svg) {
    width: 14px;
    height: 14px;
  }
  .stage .text {
    display: flex;
    flex-direction: column;
    line-height: 1.3;
  }
  .stage .stage-name {
    font-family: var(--font-display);
    font-size: 15px;
    font-weight: 650;
  }
  .stage .stage-status {
    font-size: var(--text-xs);
    color: var(--text-3);
  }
  .stage.active .stage-status {
    color: var(--text-2);
  }

  .center {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: var(--space-3);
    padding: var(--space-5);
    text-align: center;
  }
  .welcome h1 {
    font-size: 30px;
  }
  .welcome p {
    max-width: 44ch;
    margin-bottom: var(--space-3);
  }
</style>
