<!-- Which look: the model and the style, tried out side by side on the same few contents. -->
<script lang="ts">
  import { ArrowRight, Check, Plus, X } from '@lucide/svelte'
  import {
    formatDuration,
    generatedFileUrl,
    generationApi,
    type BaseModel,
    type GeneratedImage,
    type GenerationPreview,
    type LoraFile,
    type ModelFile,
    type Project,
    type TrainerStatus,
  } from './api'
  import {
    MAX_STYLES,
    SAMPLERS,
    TRIAL_CONTENTS,
    estimateSeconds,
    isActive,
    removeStyle,
    tidy,
    trialCovers,
    trialRequest,
    trialStyles,
    useTrialStyle,
    type GenerationForm,
  } from './generation'
  import GenerateColumns from './GenerateColumns.svelte'
  import GenerationProgress from './GenerationProgress.svelte'
  import type { Generations } from './generations.svelte'
  import { t } from './i18n/index.svelte'
  import ImageViewer from './ImageViewer.svelte'
  import LoraPicker from './LoraPicker.svelte'
  import ModelPicker from './ModelPicker.svelte'
  import TorchNotice from './TorchNotice.svelte'

  let {
    project,
    store,
    form,
    models,
    textEncoders,
    vaes,
    loras,
    modelsLoaded,
    trainer,
    problems,
    error,
    busy,
    modelDir = $bindable(),
    onpickmodel,
    onadddir,
    onstart,
    onnext,
  }: {
    project: Project
    store: Generations
    /** Edited in place. */
    form: GenerationForm
    models: BaseModel[]
    textEncoders: ModelFile[]
    vaes: ModelFile[]
    loras: LoraFile[]
    modelsLoaded: boolean
    trainer: TrainerStatus | null
    problems: string[]
    error: string
    busy: boolean
    modelDir: string
    onpickmodel: (path: string) => void
    onadddir: () => void
    onstart: () => void
    onnext: () => void
  } = $props()

  const selectedModel = $derived(models.find((m) => m.path === form.model))
  const anima = $derived(selectedModel?.architecture === 'anima')
  const partsMissing = $derived(anima && (!textEncoders.length || !vaes.length))
  // While files are missing there is no source to edit, but the picker still shows which model it is about.
  const picked = $derived(
    form.source ?? { architecture: selectedModel?.architecture ?? 'sdxl', base_model: form.model, text_encoder: null, vae: null },
  )
  const zeroSnr = $derived(form.source?.zero_terminal_snr ?? false)

  // --- The trial ---

  const trials = $derived((store.batches ?? []).filter((b) => b.purpose === 'trial'))
  let shownId = $state<number | null>(null) // null follows the newest
  const shown = $derived(trials.find((b) => b.id === shownId) ?? trials[0] ?? null)
  $effect(() => store.showTrial(shown?.id ?? null))
  const pictures = $derived(store.trial?.id === shown?.id ? (store.trial?.images ?? []) : [])

  /** One row for each look, its pictures in the same order everywhere. */
  const looks = $derived.by(() => {
    if (!shown) return []
    return shown.request.styles.map((style) => ({ style, images: pictures.filter((image) => image.style === style) }))
  })
  const usable = (images: GeneratedImage[]) => images.some((image) => image.state === 'ready')
  const inUse = (style: string) =>
    !!shown && tidy(form.styles[form.chosen] ?? '') === style && trialCovers({ ...shown.request, styles: trialStyles(form) }, form)

  const drawing = $derived(!!shown && isActive(shown))
  /** Every look in the form has been tried as it is now; or at least the one to be drawn with. */
  const covered = $derived(!!shown && !drawing && shown.num_drawn > 0 && trialCovers(shown.request, form))

  const settled = $derived(
    !drawing && looks.some((look) => inUse(look.style) && usable(look.images)),
  )

  const request = $derived(trialRequest(form))
  const total = $derived(request.styles.length * TRIAL_CONTENTS)
  const seconds = $derived(estimateSeconds(store.batches ?? [], form.model, total))
  const blocked = $derived(!form.source || problems.length > 0)
  // Problems the page does not already explain by what it shows.
  const unexplained = $derived(models.length && !partsMissing && trainer?.ready !== false ? problems : [])

  function start() {
    shownId = null
    onstart()
  }

  const choose = (style: string) => useTrialStyle(form, $state.snapshot(shown!.request), style)

  let stopError = $state('')
  async function stop() {
    stopError = ''
    await store.stop(shown!).catch((e) => (stopError = String(e)))
  }
  async function resume() {
    stopError = ''
    await store.resume(shown!).catch((e) => (stopError = String(e)))
  }

  // What the trial will draw, and whether the style says something that belongs to the contents.
  let preview = $state<GenerationPreview | null>(null)
  let previewed = 0
  $effect(() => {
    const body = JSON.parse(JSON.stringify(request)) as typeof request
    const mine = ++previewed
    const timer = setTimeout(async () => {
      try {
        const answer = await generationApi.preview(project.id, body)
        if (mine === previewed) preview = answer
      } catch {
        // Only a preview; the next change of the form asks again.
      }
    }, 300)
    return () => clearTimeout(timer)
  })

  // --- Looking at one picture ---

  const viewable = $derived(pictures.filter((image) => image.state === 'ready'))
  let viewing = $state<number | null>(null)
  const viewed = $derived(viewable.findIndex((image) => image.id === viewing))

  const date = (created: string) => new Date(`${created.replace(' ', 'T')}Z`).toLocaleString(document.documentElement.lang, {
    month: 'numeric',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
</script>

<GenerateColumns>
  {#snippet answers()}
    {#if trainer && !trainer.ready}<TorchNotice {trainer} />{/if}

    <section>
      <h3>{t().generate.modelTitle}</h3>
      <ModelPicker
        settings={picked}
        vPredictionHelp={t().generate.vPrediction}
        turboHelp={t().generate.animaTurbo}
        {models}
        {textEncoders}
        {vaes}
        loaded={modelsLoaded}
        selected={selectedModel}
        {partsMissing}
        bind:dir={modelDir}
        onpick={onpickmodel}
        {onadddir}
      />
      <p class="help">{t().generate.modelHelp}</p>
    </section>

    {#if selectedModel}
      <section>
        <h3>{t().generate.loraTitle}</h3>
        <LoraPicker bind:picked={form.loras} architecture={selectedModel.architecture} {loras} />
      </section>
    {/if}

    <section>
      <h3>{t().generate.styleTitle}</h3>
      <p class="help">{t().generate.styleHelp}</p>
      {#each form.styles, index (index)}
        <div class="style" class:chosen={form.styles.length > 1 && form.chosen === index}>
          <textarea
            class="textarea"
            rows="3"
            aria-label={t().generate.styleTitle}
            placeholder={t().generate.stylePlaceholder}
            bind:value={form.styles[index]}
          ></textarea>
          {#if form.styles.length > 1}
            <div class="style-foot">
              <label><input class="radio radio-xs radio-primary" type="radio" name="style" value={index} bind:group={form.chosen} />{t().generate.useStyle}</label>
              <button class="btn btn-ghost btn-xs" onclick={() => removeStyle(form, index)}><X />{t().generate.removeStyle}</button>
            </div>
          {/if}
        </div>
      {/each}
      {#if form.styles.some((style) => /<(?:lora|lyco|hypernet):/.test(style))}<p class="help warn">{t().generate.loraInStyle}</p>{/if}
      {#if preview?.warnings.includes('subject_in_style')}<p class="help warn">{t().generate.subjectInStyle}</p>{/if}
      {#if form.styles.length < MAX_STYLES}
        <button class="btn btn-sm add" onclick={() => form.styles.push(form.styles.at(-1) ?? '')}><Plus />{t().generate.addStyle}</button>
      {/if}
      <p class="help faint">{t().generate.styleWeights}</p>
    </section>

    <details>
      <summary>{t().generate.more}</summary>
      <div class="fields">
        {#if !anima}
          <label>
            <span>{t().generate.sampler}</span>
            <select class="select select-sm" bind:value={form.sampling.sampler}>
              {#each SAMPLERS as s (s)}
                {@const unsuited = zeroSnr && s === 'dpmpp_2m_karras'}
                <option value={s} disabled={unsuited}>{t().generate.samplers[s]}{unsuited ? t().generate.samplerUnsuited : ''}</option>
              {/each}
            </select>
          </label>
        {/if}
        <label><span>{t().generate.stepCount}</span><input class="input input-sm" type="number" min="1" max="150" bind:value={form.sampling.steps} /></label>
        <label><span>{t().generate.cfg}</span><input class="input input-sm" type="number" min="1" max="30" step="0.5" bind:value={form.sampling.cfg_scale} /></label>
        <label class="stacked"><span>{t().generate.negative}</span><textarea class="textarea" rows="4" bind:value={form.negative}></textarea></label>
      </div>
    </details>

  {/snippet}

  {#snippet actions()}
      {#each unexplained as problem (problem)}<p class="error">{problem}</p>{/each}
      {#if error}<p class="error">{error}</p>{/if}
      {#if !drawing}
        <p class="help">
          {t().generate.trialPlan(request.styles.length, TRIAL_CONTENTS)}
          {#if form.source}{seconds === null ? t().generate.noEstimate : t().generate.estimate(formatDuration(seconds))}{/if}
        </p>
      {/if}
      <div class="row">
        <button class={['btn', !settled && 'btn-primary']} disabled={blocked || busy || drawing} onclick={start}>
          {covered ? t().generate.trialNew(total) : t().generate.trialStart(total)}
        </button>
        {#if settled}
          <button class="btn btn-primary" onclick={onnext}>{t().generate.next}<ArrowRight /></button>
        {:else}
          <button class="btn btn-ghost" onclick={onnext}>{drawing ? t().generate.next : t().generate.skipTrial}</button>
        {/if}
      </div>
  {/snippet}

  {#snippet result()}
    {#if shown && drawing}
      <GenerationProgress batch={shown} stopping={store.stopping.has(shown.id)} stopLabel={t().generate.stopTrial} onstop={stop} />
    {/if}
    {#if stopError}<p class="failure">{stopError}</p>{/if}

    {#if shown}
      {#if !drawing && shown.status === 'failed'}
        <div class="failure">
          <span>{t().generate.failedAt(shown.num_drawn, shown.num_images)}{t().common.comma}{shown.error ?? t().generate.crashed(shown.directory)}</span>
          {#if shown.resumable}<button class="btn btn-sm" onclick={resume}>{t().generate.retry(shown.num_images - shown.num_drawn)}</button>{/if}
        </div>
      {/if}
      <div class="result-head">
        <h3>{shown.num_drawn && !drawing ? (looks.length > 1 ? t().generate.trialPickMany : t().generate.trialPick) : t().generate.trialTitle}</h3>
        <span class="spacer"></span>
        {#if trials.length > 1}
          <select class="select select-sm history" aria-label={t().generate.trialTitle} value={shown.id} onchange={(e) => (shownId = Number(e.currentTarget.value))}>
            {#each trials as trial (trial.id)}
              <option value={trial.id}>{t().generate.trialOf(date(trial.created_at), trial.request.styles.length)}</option>
            {/each}
          </select>
        {/if}
      </div>
      <div class="looks" class:single={looks.length === 1}>
        {#each looks as look (look.style)}
          <article>
            <div class="look-head">
              <p title={look.style}>{look.style || t().generate.emptyStyle}</p>
              {#if inUse(look.style) && usable(look.images)}
                <span class="in-use"><Check />{t().generate.lookInUse}</span>
              {:else}
                <button class="btn btn-sm btn-soft" disabled={!usable(look.images)} onclick={() => choose(look.style)}>{t().generate.chooseLook}</button>
              {/if}
            </div>
            <div class="pictures">
              {#each look.images as image (image.id)}
                {#if image.state === 'ready'}
                  <button class="picture" style:aspect-ratio="{image.width} / {image.height}" title={image.content} onclick={() => (viewing = image.id)}>
                    <img src={generatedFileUrl(image.id)} alt={image.content} />
                  </button>
                {:else}
                  <div class="picture blank" style:aspect-ratio="{image.width} / {image.height}" title={image.error ?? image.content}>
                    <span class:mono={!image.error}>{image.error ? t().generate.someMissing(1) : image.content}</span>
                  </div>
                {/if}
              {/each}
            </div>
          </article>
        {/each}
      </div>
    {:else if store.batches}
      <div class="empty">
        <h3>{t().generate.trialEmptyTitle}</h3>
        <p class="muted">{t().generate.trialEmptyBody}</p>
        <ol>
          {#each preview?.images.slice(0, TRIAL_CONTENTS) ?? [] as scene (scene.seed)}
            <li><span class="frame"><span class:wide={scene.width > scene.height} style:aspect-ratio="{scene.width} / {scene.height}"></span></span><span>{scene.content}</span></li>
          {/each}
        </ol>
      </div>
    {/if}
  {/snippet}
</GenerateColumns>

{#if viewed >= 0}
  {@const image = viewable[viewed]}
  <ImageViewer
    src={generatedFileUrl(image.id)}
    alt={image.content}
    index={viewed}
    total={viewable.length}
    onmove={(index) => (viewing = viewable[index].id)}
    onclose={() => (viewing = null)}
  >
    <h4>{t().generate.viewer.style}</h4>
    <p class="mono">{image.style || t().generate.emptyStyle}</p>
    <h4>{t().generate.viewer.content}</h4>
    <p class="mono">{image.content}</p>
    <button class="btn btn-primary" onclick={() => ((viewing = null), choose(image.style))}><Check />{t().generate.chooseLook}</button>
  </ImageViewer>
{/if}

<style>
  .failure {
    flex: none;
    display: flex;
    align-items: center;
    gap: var(--space-3);
    padding: var(--space-2) var(--space-4);
    background: color-mix(in srgb, var(--danger) 14%, var(--surface));
    overflow-wrap: anywhere;
  }
  .failure span {
    flex: 1;
    min-width: 0;
  }
  .spacer {
    flex: 1;
  }
  .faint {
    color: var(--text-3);
  }
  .mono {
    font-family: var(--font-mono);
    font-size: var(--text-sm);
  }
  .style {
    display: flex;
    flex-direction: column;
    gap: var(--space-1);
  }
  .style-foot {
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .style-foot label {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: var(--text-sm);
    color: var(--text-2);
  }
  .style.chosen .style-foot label {
    color: var(--text);
  }
  .style.chosen .textarea {
    border-color: var(--accent);
  }
  .add {
    align-self: flex-start;
  }
  .fields {
    display: grid;
    gap: var(--space-2);
    padding-top: var(--space-3);
  }
  .fields label {
    display: grid;
    grid-template-columns: 96px 1fr;
    align-items: center;
    gap: var(--space-2);
    color: var(--text-2);
  }
  .fields label.stacked {
    grid-template-columns: 1fr;
    gap: var(--space-1);
  }

  .result-head {
    display: flex;
    align-items: center;
    gap: var(--space-3);
    padding: var(--space-4) var(--space-4) 0;
    min-height: 48px;
    flex: none;
  }
  .history {
    width: auto;
  }
  .looks {
    flex: 1;
    overflow: auto;
    display: grid;
    /* A row for each look, the same content below the same content: two looks fit on the screen at once. */
    --row: clamp(180px, 29vh, 340px);
    grid-template-columns: minmax(0, 1fr);
    align-content: start;
    gap: var(--space-5);
    padding: var(--space-3) var(--space-4) var(--space-5);
  }
  .looks.single {
    --row: clamp(220px, 46vh, 460px);
  }
  article {
    display: flex;
    flex-direction: column;
    gap: var(--space-3);
    min-width: 0;
  }
  .look-head {
    display: flex;
    align-items: center;
    gap: var(--space-3);
  }
  .look-head p {
    flex: 1;
    min-width: 0;
    font-family: var(--font-mono);
    font-size: var(--text-sm);
    line-height: 1.5;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    overflow-wrap: anywhere;
  }
  .in-use {
    display: flex;
    align-items: center;
    gap: 6px;
    height: 2rem;
    color: var(--accent);
    font-weight: 550;
  }
  .in-use :global(svg) {
    width: 15px;
    height: 15px;
  }
  .pictures {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
  }
  .picture {
    height: var(--row);
    max-width: 100%;
    border-radius: var(--radius);
    overflow: hidden;
    background: var(--surface-2);
    outline: 2px solid transparent;
    outline-offset: 2px;
    cursor: zoom-in;
  }
  .picture:hover {
    outline-color: var(--border-strong);
  }
  .picture:focus-visible {
    outline-color: var(--accent);
  }
  .picture img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }
  .picture.blank {
    display: grid;
    place-items: center;
    background: none;
    border: 1px dashed var(--border-strong);
    color: var(--text-3);
    font-size: var(--text-sm);
    line-height: 1.6;
    text-align: center;
    padding: var(--space-3);
    cursor: default;
    outline: none;
  }
  .empty {
    margin: auto;
    max-width: 560px;
    padding: var(--space-5);
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
  }
  .empty h3 {
    font-size: var(--text-xl);
  }
  .empty ol {
    display: flex;
    flex-direction: column;
    gap: var(--space-3);
    margin-top: var(--space-3);
  }
  .empty li {
    display: grid;
    grid-template-columns: 34px 1fr;
    gap: var(--space-3);
    align-items: center;
    font-family: var(--font-mono);
    font-size: var(--text-sm);
    color: var(--text-2);
  }
  .frame {
    display: grid;
    place-items: center;
  }
  .frame span {
    height: 32px;
    border: 1.5px solid var(--border-strong);
    border-radius: 4px;
  }
  .frame span.wide {
    height: auto;
    width: 32px;
  }
</style>
