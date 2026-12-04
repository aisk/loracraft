<script lang="ts">
  import { Play, Plus, X } from '@lucide/svelte'
  import AdvancedSettings from './AdvancedSettings.svelte'
  import {
    api,
    formatDuration,
    runApi,
    splitTags,
    type BaseModel,
    type DatasetImage,
    type ModelFile,
    type Project,
    type Run,
    type TrainerStatus,
    type TrainSettings,
  } from './api'
  import { countAdvice } from './guidance'
  import { around, t } from './i18n/index.svelte'
  import ModelPicker from './ModelPicker.svelte'
  import { CAPACITIES, initialSettings, SAMPLING, samplingFor, SIZES, switchModel } from './trainSettings'

  let {
    project,
    images,
    lastRun,
    onstart,
    ongotodataset,
    onimageschange,
  }: {
    project: Project
    images: DatasetImage[]
    lastRun: Run | null
    onstart: (run: Run) => void
    ongotodataset: () => void
    onimageschange: () => void
  } = $props()

  // svelte-ignore state_referenced_locally -- the form starts from what there is when it opens
  let settings = $state(initialSettings(project, images, lastRun && ($state.snapshot(lastRun.config) as TrainSettings)))
  let models = $state<BaseModel[]>([])
  let textEncoders = $state<ModelFile[]>([])
  let vaes = $state<ModelFile[]>([])
  let modelsLoaded = $state(false)
  let trainer = $state<TrainerStatus | null>(null)
  let modelDir = $state('')
  let error = $state('')
  let starting = $state(false)

  async function loadModels() {
    const result = await runApi.models()
    models = result.models
    textEncoders = result.text_encoders
    vaes = result.vaes
    modelsLoaded = true
    if (!models.some((m) => m.path === settings.base_model)) pickModel(models[0]?.path ?? '')
    else if (settings.architecture === 'anima') pickAnimaParts()
  }
  loadModels().catch((e) => (error = String(e)))
  runApi
    .trainer()
    .then((status) => {
      trainer = status
      // The trainer only does full precision on Apple Silicon: show what will actually happen.
      if (status.device === 'mps') settings.mixed_precision = 'no'
    })
    .catch((e) => (error = String(e)))

  function pickModel(path: string) {
    const model = models.find((m) => m.path === path)
    switchModel(settings, path, model)
    if (model?.architecture === 'anima') pickAnimaParts()
  }

  /** Keep the chosen text encoder and VAE if they are still there, else take the first found. */
  function pickAnimaParts() {
    if (!textEncoders.some((f) => f.path === settings.text_encoder)) settings.text_encoder = textEncoders[0]?.path ?? null
    if (!vaes.some((f) => f.path === settings.vae)) settings.vae = vaes[0]?.path ?? null
  }

  async function addModelDir() {
    try {
      const current = await runApi.getSettings()
      await runApi.saveSettings({ model_dirs: [...current.model_dirs, modelDir] })
      modelDir = ''
      error = ''
      await loadModels()
      if (!models.length) error = t().setup.noModelInFolder
      else if (anima && animaPartsMissing) error = t().setup.animaPartsNotInFolder
    } catch (e) {
      error = String(e)
    }
  }

  const selectedModel = $derived(models.find((m) => m.path === settings.base_model))
  const anima = $derived(settings.architecture === 'anima')
  const animaPartsMissing = $derived(anima && (!settings.text_encoder || !settings.vae))
  const steps = $derived(Math.ceil((images.length * settings.repeats) / settings.batch_size) * settings.epochs)
  // The last run's speed says nothing about another kind of model (Anima steps take ~2.5x SDXL's).
  const secondsPerStep = $derived(
    lastRun && (lastRun.config.architecture ?? 'sdxl') === settings.architecture
      ? lastRun.progress.seconds_per_step
      : null,
  )

  const count = $derived(countAdvice(project.kind, images.length))
  const uncaptioned = $derived(images.filter((i) => !i.caption).length)
  const withTrigger = $derived(
    project.trigger ? images.filter((i) => splitTags(i.caption).includes(project.trigger)).length : 0,
  )
  const size = $derived(
    SIZES.findIndex((s) => s.width === settings.sample_prompts[0]?.width && s.height === settings.sample_prompts[0]?.height),
  )

  function setSize(index: number) {
    for (const p of settings.sample_prompts) Object.assign(p, { width: SIZES[index].width, height: SIZES[index].height })
  }

  function addPrompt() {
    const base = settings.sample_prompts[0]
    const sampling = SAMPLING[samplingFor(settings.architecture, settings.base_model)]
    settings.sample_prompts.push({
      prompt: project.trigger ? `${project.trigger}, ` : '',
      negative_prompt: base?.negative_prompt ?? sampling.negative,
      width: base?.width ?? SIZES[0].width,
      height: base?.height ?? SIZES[0].height,
      steps: base?.steps ?? sampling.steps,
      cfg_scale: base?.cfg_scale ?? sampling.cfg_scale,
      seed: 1000 + settings.sample_prompts.length,
    })
  }

  async function addTriggerToAll() {
    await api.editTags({ image_ids: images.map((i) => i.id), add: [project.trigger], add_position: 'start' })
    onimageschange()
  }

  async function start() {
    starting = true
    error = ''
    try {
      const config = $state.snapshot(settings) as TrainSettings
      config.sample_prompts = config.sample_prompts.filter((p) => p.prompt.trim())
      onstart(await runApi.create(project.id, '', config))
    } catch (e) {
      error = String(e)
      starting = false
    }
  }

  const torchHelp = $derived(around(t().setup.torchHelp))
</script>

<div class="setup">
  <div class="form">
    {#if images.length === 0}
      <div class="notice">
        <p>{t().setup.noImages}</p>
        <button class="btn btn-sm btn-primary" onclick={ongotodataset}>{t().setup.gotoDataset}</button>
      </div>
    {/if}

    {#if trainer && !trainer.ready}
      <div class="notice column">
        {#if trainer.problem === 'missing'}
          <p>{t().setup.torchMissing}</p>
        {:else if trainer.problem === 'no_gpu'}
          <p>{t().setup.torchNoGpu(trainer.torch_version)}</p>
        {:else}
          <p>{t().setup.torchBroken}</p>
        {/if}
        <p class="help">
          {torchHelp[0]}<a class="link" href="https://pytorch.org/get-started/locally/" target="_blank" rel="noreferrer">pytorch.org</a>{torchHelp[1]}
        </p>
        <code class="mono command">
          "{trainer.python}" -m pip install torch --index-url &lt;{t().setup.installSource}&gt;{trainer.problem === 'missing' ? '' : ' --force-reinstall'}
        </code>
      </div>
    {/if}

    <section>
      <h2>{t().setup.modelTitle}</h2>
      <p class="help">{t().setup.modelHelp}</p>
      <ModelPicker
        {settings}
        {models}
        {textEncoders}
        {vaes}
        loaded={modelsLoaded}
        selected={selectedModel}
        partsMissing={animaPartsMissing}
        bind:dir={modelDir}
        onpick={pickModel}
        onadddir={addModelDir}
      />
    </section>

    <section>
      <h2>{t().setup.lengthTitle}</h2>
      <p class="help">{t().setup.lengthHelp(settings.repeats)}</p>
      <div class="line">
        <input type="number" class="input input-sm short" min="1" max="200" bind:value={settings.epochs} />
        <span>{t().setup.rounds}</span>
        <span class="muted num">
          {t().setup.totalSteps(steps)}{#if secondsPerStep}{t().setup.estimate(formatDuration(steps * secondsPerStep))}{/if}
        </span>
      </div>
    </section>

    <section>
      <h2>{t().setup.capacityTitle}</h2>
      <div class="choices">
        {#each CAPACITIES as dim (dim)}
          <button
            class="choice"
            class:active={settings.network_dim === dim}
            onclick={() => ((settings.network_dim = dim), (settings.network_alpha = dim / 2))}
          >
            <strong>{t().setup.capacities[dim].name}</strong>
            <span>{t().setup.capacities[dim].hint}</span>
          </button>
        {/each}
      </div>
    </section>

    <section>
      <h2>{t().setup.samplesTitle}</h2>
      <p class="help">{t().setup.samplesHelp}</p>
      {#each settings.sample_prompts as prompt, index (index)}
        <div class="line top">
          <textarea class="textarea wide" rows="2" bind:value={prompt.prompt}></textarea>
          <button class="btn btn-sm btn-ghost btn-square" title={t().setup.removePrompt} onclick={() => settings.sample_prompts.splice(index, 1)}><X /></button>
        </div>
      {/each}
      <div class="line">
        <button class="btn btn-sm" onclick={addPrompt}><Plus />{t().setup.addPrompt}</button>
        <select class="select select-sm" value={size} onchange={(e) => setSize(Number(e.currentTarget.value))}>
          {#each SIZES as s, i (s.shape)}<option value={i}>{t().setup.sizes[s.shape]} {s.width}×{s.height}</option>{/each}
        </select>
      </div>
    </section>

    <AdvancedSettings {settings} {trainer} />
  </div>

  <aside>
    <h2>{t().setup.summaryTitle}</h2>
    <dl>
      <dt>{t().setup.images}</dt>
      <dd class="num">{t().setup.imageCount(images.length)}</dd>
      <dt>{t().setup.baseModel}</dt>
      <dd>{selectedModel?.name ?? t().setup.notChosen}</dd>
      <dt>{t().setup.length}</dt>
      <dd class="num">{t().setup.lengthValue(settings.epochs, steps)}</dd>
      <dt>{t().setup.output}</dt>
      <dd class="num">{t().setup.outputValue(Math.ceil(settings.epochs / settings.save_every_n_epochs))}</dd>
    </dl>

    {#if images.length > 0 && !count.ok}
      <p class="warn">
        {t().setup.fewImages(count.text)}<button class="link link-primary" onclick={ongotodataset}>{t().setup.gotoDataset}</button>
      </p>
    {/if}
    {#if uncaptioned > 0}
      <p class="warn">{t().setup.uncaptioned(uncaptioned)}<button class="link link-primary" onclick={ongotodataset}>{t().setup.fix}</button></p>
    {/if}
    {#if project.kind !== 'style' && !project.trigger}
      <p class="warn">{t().setup.noTrigger}</p>
    {:else if project.trigger && images.length > 0 && withTrigger < images.length}
      {@const [before, after] = around(t().setup.triggerPartial(withTrigger, images.length))}
      <p class="warn">
        {before}<code>{project.trigger}</code>{after}
        <button class="link link-primary" onclick={addTriggerToAll}>{t().common.addTriggerToAll}</button>
      </p>
    {/if}
    {#if lastRun}
      <p class="muted small">{t().setup.inherited(lastRun.name)}</p>
    {/if}
    {#if error}<p class="error">{error}</p>{/if}

    <button class="btn btn-primary btn-lg start" disabled={starting || !settings.base_model || animaPartsMissing || images.length === 0 || trainer?.ready === false} onclick={start}>
      <Play />{t().setup.start}
    </button>
  </aside>
</div>

<style>
  .setup {
    flex: 1;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 300px;
    min-height: 0;
  }
  .form {
    overflow-y: auto;
    padding: var(--space-5) var(--space-5) 64px;
    display: flex;
    flex-direction: column;
    gap: 28px;
  }
  .form > * {
    max-width: 640px;
    width: 100%;
  }
  section {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
  }
  h2 {
    font-size: var(--text-lg);
  }
  .help {
    margin: 0;
    color: var(--text-2);
    line-height: 1.6;
  }
  .line {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .line.top {
    align-items: flex-start;
  }
  .wide {
    flex: 1;
  }
  .mono {
    font-family: var(--font-mono);
    font-size: var(--text-sm);
  }
  .short {
    width: 88px;
  }
  .line .select {
    width: auto;
  }

  .choices {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: var(--space-2);
  }
  .choice {
    padding: var(--space-3) var(--space-4);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-lg);
    background: var(--bg);
    transition: border-color 0.12s;
    display: flex;
    flex-direction: column;
    gap: var(--space-1);
    text-align: left;
    white-space: normal;
    align-items: flex-start;
  }
  .choice span {
    color: var(--text-2);
    font-size: var(--text-sm);
    line-height: 1.5;
  }
  .choice strong {
    font-family: var(--font-display);
    font-size: 15px;
  }
  .choice:hover {
    border-color: var(--text-3);
  }
  .choice.active {
    border-color: var(--accent);
    box-shadow: inset 0 0 0 1px var(--accent);
    background: var(--accent-bg);
  }
  .choice.active strong {
    color: var(--accent);
  }

  .notice {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-3);
    padding: var(--space-3) var(--space-4);
    border-radius: var(--radius-lg);
    background: var(--accent-bg);
  }
  .notice p {
    margin: 0;
  }
  .notice.column {
    flex-direction: column;
    align-items: stretch;
    gap: var(--space-2);
  }
  .command {
    overflow-wrap: anywhere;
    user-select: all;
  }

  aside {
    display: flex;
    flex-direction: column;
    gap: var(--space-3);
    padding: var(--space-5) var(--space-4);
    background: var(--bg);
    border-left: 1px solid var(--border);
    overflow-y: auto;
  }
  dl {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: var(--space-2) var(--space-3);
    margin: 0;
  }
  dt {
    color: var(--text-2);
  }
  dd {
    margin: 0;
    text-align: right;
    overflow-wrap: anywhere;
  }
  aside p {
    margin: 0;
    line-height: 1.6;
  }
  .warn {
    color: var(--warn);
    font-size: var(--text-sm);
  }
  .error {
    color: var(--danger);
    font-size: var(--text-sm);
    overflow-wrap: anywhere;
  }
  .small {
    font-size: var(--text-sm);
  }
  .start {
    margin-top: var(--space-2);
  }
</style>
