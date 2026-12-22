<!--
  A training set drawn by another model, as the three things the user has to settle: which look, what
  is in the pictures, which ones are good. Any of them can be gone back to at any time.
-->
<script lang="ts">
  import { X } from '@lucide/svelte'
  import { onMount } from 'svelte'
  import {
    errorText,
    generationApi,
    runApi,
    type BaseModel,
    type DatasetImage,
    type LoraFile,
    type ModelFile,
    type Project,
    type TrainerStatus,
  } from './api'
  import GenerateContent from './GenerateContent.svelte'
  import GenerateLook from './GenerateLook.svelte'
  import GeneratePick from './GeneratePick.svelte'
  import {
    GENERATE_STEPS,
    currentBatch,
    followModel,
    formFrom,
    fullRequest,
    plannedImages,
    randomSeed,
    relocate,
    restoreForm,
    tally,
    tidy,
    trialRequest,
    type GenerateStep,
    type GenerationForm,
  } from './generation'
  import { Generations } from './generations.svelte'
  import { t } from './i18n/index.svelte'
  import { readStored, writeStored } from './storage'

  let {
    project,
    imageCount,
    gpuUser,
    step = $bindable(),
    onclose,
    onadded,
    onprojectsettings,
  }: {
    project: Project
    imageCount: number
    /** Another project that is using the GPU or waiting for it. */
    gpuUser: { kind: 'training' | 'generation'; project: string } | null
    step: GenerateStep
    onclose: () => void
    /** Kept pictures were copied into the dataset. */
    onadded: (images: DatasetImage[]) => void
    onprojectsettings: () => void
  } = $props()

  // svelte-ignore state_referenced_locally -- the panel is made anew for each project
  const store = new Generations(project.id)
  onMount(() => {
    store.start()
    return () => store.close()
  })
  // Something else may start or stop a batch, such as an agent using the API.
  const active = $derived(project.active_generations ?? 0)
  let seenActive = -1
  $effect(() => {
    if (seenActive >= 0 && active !== seenActive) store.refresh()
    seenActive = active
  })

  // --- The form: kept in the browser as it is typed, so that a reload loses nothing ---

  // svelte-ignore state_referenced_locally
  const storageKey = `generate:${project.id}`
  let form = $state<GenerationForm | null>(null)
  let problems = $state<string[]>([])
  let error = $state('')

  let models = $state<BaseModel[]>([])
  let textEncoders = $state<ModelFile[]>([])
  let vaes = $state<ModelFile[]>([])
  let loras = $state<LoraFile[]>([])
  let modelsLoaded = $state(false)
  let trainer = $state<TrainerStatus | null>(null)

  async function loadModels() {
    const found = await runApi.models()
    models = found.models
    textEncoders = found.text_encoders
    vaes = found.vaes
    loras = found.loras
    modelsLoaded = true
    return found
  }

  async function init() {
    const saved = readStored(storageKey)
    const [draft, status, found] = await Promise.all([generationApi.draft(project.id), runApi.trainer(), loadModels()])
    trainer = status
    const restored = restoreForm(saved, formFrom(draft.request))
    relocate(restored, found)
    problems = draft.problems
    form = restored
    // The model may have been moved since, or its missing files may have turned up.
    const there = models.some((m) => m.path === restored.model)
    if (models.length && (!there || !restored.source)) await pickModel(there ? restored.model : models[0].path)
    else if (restored.source) problems = trainer.ready ? [] : draft.problems
  }
  init().catch((e) => (error = String(e)))

  $effect(() => {
    if (form) writeStored(storageKey, $state.snapshot(form))
  })

  let asked = 0
  async function pickModel(path: string) {
    if (!form) return
    const mine = ++asked
    form.model = path
    form.source = null // nothing may be drawn with the settings of the one before
    try {
      const draft = await generationApi.draft(project.id, path)
      if (mine !== asked) return
      followModel(form, path, draft.request)
      problems = draft.problems
      error = ''
    } catch (e) {
      if (mine === asked) error = String(e)
    }
  }

  let modelDir = $state('')
  async function addModelDir() {
    if (!form) return
    try {
      const { model_dirs } = await runApi.getSettings()
      await runApi.saveSettings({ model_dirs: [...model_dirs, modelDir] })
      modelDir = ''
      error = ''
      await loadModels()
      if (!models.length) error = t().setup.noModelInFolder
      else await pickModel(models.some((m) => m.path === form!.model) ? form.model : models[0].path)
      if (models.length && !form.source && !error) error = t().setup.animaPartsNotInFolder
    } catch (e) {
      error = String(e)
    }
  }

  // --- Drawing ---

  let busy = $state(false)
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

  const startTrial = () =>
    attempt(async () => {
      const batch = await generationApi.create(project.id, trialRequest($state.snapshot(form!)))
      store.showTrial(batch.id)
      await store.refresh()
    })

  const startFull = () =>
    attempt(async () => {
      await generationApi.create(project.id, fullRequest($state.snapshot(form!)))
      form!.seed = randomSeed() // the next batch is to show something else
      await store.refresh()
      step = 'pick'
    })

  function goto(next: GenerateStep) {
    error = ''
    step = next
  }

  // --- Where each question stands ---

  const statuses = $derived.by((): Record<GenerateStep, { text: string; live: boolean }> => {
    const m = t().generate
    const batches = store.batches ?? []
    const progress = (purpose: 'trial' | 'full') => {
      const batch = currentBatch(batches.filter((b) => b.purpose === purpose))
      if (!batch) return null
      return { text: batch.status === 'queued' ? m.queued : m.drawing(batch.num_drawn, batch.num_images), live: true }
    }
    const counts = tally(store.candidates ?? [], store.redraw)
    return {
      look: progress('trial') ?? { text: form ? m.lookChosen(tidy(form.styles[form.chosen] ?? '')) : '', live: false },
      content: { text: form ? m.contentPlanned(plannedImages(form)) : '', live: false },
      pick: progress('full') ?? {
        text: counts.undecided
          ? m.pickLeft(counts.undecided)
          : counts.kept
            ? m.pickKept(counts.kept)
            : counts.all
              ? m.pickDone
              : m.pickNone,
        live: false,
      },
    }
  })
</script>

<div class="panel">
  <header>
    <h2 class="sr-only">{t().generate.title}</h2>
    <nav aria-label={t().generate.title}>
      {#each GENERATE_STEPS as id (id)}
        <button class="question" class:active={step === id} aria-current={step === id ? 'step' : undefined} onclick={() => goto(id)}>
          <span class="name">{t().generate.steps[id]}</span>
          <span class="standing num" title={statuses[id].text}>
            {#if statuses[id].live}<span class="live"></span>{/if}<span class="ellipsis">{statuses[id].text}</span>
          </span>
        </button>
      {/each}
    </nav>
    <button class="btn btn-sm" title={t().common.close} onclick={onclose}><X /><span class="close-text">{t().common.close}</span></button>
  </header>

  {#if store.error}<p class="failure">{store.error}</p>{/if}

  {#if step === 'pick'}
    <GeneratePick {project} {store} {onadded} ongotodataset={onclose} ongotocontent={() => goto('content')} {onprojectsettings} />
  {:else if !form}
    <p class="reading muted">{error || t().common.loading}</p>
  {:else if step === 'look'}
    <GenerateLook
      {project}
      {store}
      {form}
      {models}
      {textEncoders}
      {vaes}
      {loras}
      {modelsLoaded}
      {trainer}
      {problems}
      {error}
      {busy}
      bind:modelDir
      onpickmodel={pickModel}
      onadddir={addModelDir}
      onstart={startTrial}
      onnext={() => goto('content')}
    />
  {:else}
    <GenerateContent
      {project}
      {store}
      {form}
      {trainer}
      {problems}
      {error}
      {busy}
      {imageCount}
      {gpuUser}
      onstart={startFull}
      ongotolook={() => goto('look')}
      {onprojectsettings}
    />
  {/if}
</div>

<style>
  .panel {
    position: absolute;
    inset: 0;
    z-index: 5;
    background: var(--bg);
    display: flex;
    flex-direction: column;
    container: generate / inline-size;
  }
  header {
    display: flex;
    align-items: center;
    gap: var(--space-4);
    padding: 0 var(--space-5) 0 calc(var(--space-5) - var(--space-3));
    border-bottom: 1px solid var(--border);
    background: var(--surface);
    flex: none;
  }
  nav {
    flex: 1;
    display: flex;
    min-width: 0;
  }
  .question {
    flex: 0 1 260px;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 1px;
    padding: var(--space-3) var(--space-3) 10px;
    border-bottom: 2px solid transparent;
    margin-bottom: -1px;
    text-align: left;
    line-height: 1.35;
    color: var(--text-2);
    transition: color 0.12s;
  }
  .question:hover {
    color: var(--text);
  }
  .question.active {
    color: var(--text);
    border-bottom-color: var(--accent);
  }
  .question:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: -3px;
    border-radius: var(--radius);
  }
  .name {
    font-family: var(--font-display);
    font-size: 15px;
    font-weight: 650;
  }
  .standing {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: var(--text-xs);
    color: var(--text-3);
    min-width: 0;
  }
  .question.active .standing {
    color: var(--text-2);
  }
  .ellipsis,
  .name {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .live {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
    flex: none;
    animation: pulse 1.6s ease-in-out infinite;
  }
  @keyframes pulse {
    50% {
      box-shadow: 0 0 0 4px color-mix(in oklab, var(--accent) 25%, transparent);
    }
  }
  .reading {
    padding: var(--space-5);
  }
  .failure {
    flex: none;
    padding: var(--space-2) var(--space-5);
    background: color-mix(in srgb, var(--danger) 14%, var(--surface));
    font-size: var(--text-sm);
  }
  @container generate (max-width: 720px) {
    header {
      padding: 0 var(--space-3) 0 var(--space-1);
      gap: var(--space-2);
    }
    .close-text {
      display: none;
    }
    .question {
      padding-inline: var(--space-2);
    }
    .name {
      font-size: 14px;
    }
  }
</style>
