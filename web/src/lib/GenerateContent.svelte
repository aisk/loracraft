<!-- What is in the pictures: who, where and how many, with examples of what that comes to. -->
<script lang="ts">
  import { untrack } from 'svelte'
  import { Shuffle } from '@lucide/svelte'
  import { formatDuration, generationApi, type GenerationPreview, type Project, type TrainerStatus } from './api'
  import {
    DIRECTIONS,
    MAX_IMAGES,
    TRAIT_WARNINGS,
    asksForTraits,
    estimateSeconds,
    fullRequest,
    plannedImages,
    promptParts,
    randomSeed,
    type GenerationForm,
  } from './generation'
  import GenerateColumns from './GenerateColumns.svelte'
  import type { Generations } from './generations.svelte'
  import { countRange, kindNoun } from './guidance'
  import { t } from './i18n/index.svelte'
  import TorchNotice from './TorchNotice.svelte'

  let {
    project,
    store,
    form,
    trainer,
    problems,
    error,
    busy,
    imageCount,
    gpuUser,
    onstart,
    ongotolook,
    onprojectsettings,
  }: {
    project: Project
    store: Generations
    /** Edited in place. */
    form: GenerationForm
    trainer: TrainerStatus | null
    problems: string[]
    error: string
    busy: boolean
    imageCount: number
    gpuUser: { kind: 'training' | 'generation'; project: string } | null
    onstart: () => void
    ongotolook: () => void
    onprojectsettings: () => void
  } = $props()

  const PRESETS = ['varied', 'character'] as const
  const EXAMPLES = 12

  const total = $derived(plannedImages(form))
  const seconds = $derived(estimateSeconds(store.batches ?? [], form.model, total))
  const traits = $derived(
    {
      character: { title: t().generate.traitsCharacter, help: t().generate.traitsCharacterHelp, example: t().generate.traitsCharacterPlaceholder },
      concept: { title: t().generate.traitsConcept, help: t().generate.traitsConceptHelp, example: t().generate.traitsConceptPlaceholder },
      style: { title: t().generate.traitsStyle, help: t().generate.traitsStyleHelp, example: t().generate.traitsCharacterPlaceholder },
    }[project.kind],
  )

  let preview = $state<GenerationPreview | null>(null)
  let previewError = $state('')
  let asked = 0
  const trigger = $derived(project.trigger) // the project itself is a new object at every poll
  const projectId = $derived(project.id)
  $effect(() => {
    const body = JSON.parse(JSON.stringify(fullRequest(form))) as ReturnType<typeof fullRequest>
    void trigger // it is part of the captions shown
    if (total > MAX_IMAGES) return
    const id = projectId
    const mine = ++asked
    const timer = setTimeout(
      async () => {
        try {
          const answer = await generationApi.preview(id, body)
          if (mine === asked) (preview = answer), (previewError = '')
        } catch (e) {
          if (mine === asked) previewError = String(e)
        }
      },
      untrack(() => preview) ? 300 : 0, // not a reason to ask again: every answer would lead to a new question
    )
    return () => clearTimeout(timer)
  })
  const warnings = $derived(preview?.warnings ?? [])
  const traitWarnings = $derived(TRAIT_WARNINGS.filter((code) => warnings.includes(code)))
  const [first, ...others] = $derived(preview?.images ?? [])

  function warningText(code: (typeof TRAIT_WARNINGS)[number]) {
    const m = t().generate.warnings
    if (code === 'not_described') return m.not_described[project.kind]
    return code === 'single_character' ? m.single_character : m.subject_not_counted
  }
</script>

<GenerateColumns>
  {#snippet answers()}
    {#if trainer && !trainer.ready}<TorchNotice {trainer} />{/if}

    {#if project.kind === 'style'}
      <section>
        <h3>{t().generate.who}</h3>
        <div class="choices">
          {#each PRESETS as preset (preset)}
            <button class="choice" class:active={form.preset === preset} aria-pressed={form.preset === preset} onclick={() => (form.preset = preset)}>
              <strong>{t().generate.whoOptions[preset].name}</strong>
              <span>{t().generate.whoOptions[preset].hint}</span>
            </button>
          {/each}
        </div>
      </section>
    {/if}

    {#if asksForTraits(project.kind, form)}
      <section>
        <h3>{traits.title}</h3>
        <p class="help">{traits.help}</p>
        <textarea class="textarea" rows="2" aria-label={traits.title} placeholder={traits.example} bind:value={form.fixedTags}></textarea>
        {#each traitWarnings as code (code)}<p class="help warn">{warningText(code)}</p>{/each}
      </section>
    {/if}

    <section>
      <h3>{t().generate.direction}</h3>
      <div class="chips">
        {#each DIRECTIONS as direction (direction)}
          <button
            class={['btn btn-sm', form.direction === direction && 'btn-primary btn-soft']}
            aria-pressed={form.direction === direction}
            onclick={() => (form.direction = direction)}>{t().generate.directions[direction]}</button
          >
        {/each}
      </div>
      <p class="help">{t().generate.directionHints[form.direction]}</p>
    </section>

    <section>
      <h3>{t().generate.count}</h3>
      <div class="line">
        <input class="input input-sm short num" type="number" min="0" max={MAX_IMAGES} aria-label={t().generate.count} bind:value={form.count} />
        <span>{t().generate.countUnit}</span>
      </div>
      <p class="help">{form.count ? t().generate.countHelp : t().generate.countNone}</p>
      <p class="help">{t().generate.countAdvice(imageCount, kindNoun(project.kind), countRange(project.kind))}</p>
    </section>

    <section>
      <h3>{t().generate.own}</h3>
      <p class="help">{t().generate.ownHelp}</p>
      <textarea class="textarea own" rows="4" wrap="off" aria-label={t().generate.own} placeholder={t().generate.ownPlaceholder} bind:value={form.ownPrompts}></textarea>
      {#if form.ownPrompts.trim()}
        <label class="line">
          <span>{t().generate.ownEach}</span>
          <input class="input input-sm short num" type="number" min="1" max="100" bind:value={form.imagesPerPrompt} />
          <span>{t().generate.countUnit}</span>
        </label>
      {/if}
    </section>
  {/snippet}

  {#snippet actions()}
    {#if warnings.includes('no_trigger')}
      <p class="help warn">
        {t().generate.warnings.no_trigger}
        <button class="link link-primary" onclick={onprojectsettings}>{t().generate.setTrigger}</button>
      </p>
    {/if}
    {#if warnings.includes('subject_in_style')}
      <p class="help warn">
        {t().generate.subjectInStyle}
        <button class="link link-primary" onclick={ongotolook}>{t().common.change}</button>
      </p>
    {/if}
    {#if !form.source}
      <p class="error">
        {t().generate.noModel}
        <button class="link link-primary" onclick={ongotolook}>{t().generate.modelTitle}</button>
      </p>
    {:else if trainer?.ready !== false}
      {#each problems as problem (problem)}<p class="error">{problem}</p>{/each}
    {/if}
    {#if error}<p class="error">{error}</p>{/if}
    {#if total > MAX_IMAGES}
      <p class="error">{t().generate.tooMany(MAX_IMAGES)}</p>
    {:else if total === 0}
      <p class="help">{t().generate.nothing}</p>
    {:else if form.source}
      <p class="help">{seconds === null ? t().generate.noEstimate : t().generate.estimate(formatDuration(seconds))}</p>
    {/if}
    {#if gpuUser}
      <p class="help">
        {gpuUser.kind === 'training' ? t().generate.busyTraining(gpuUser.project) : t().generate.busyDrawing(gpuUser.project)}
      </p>
    {/if}
    <div class="row">
      <button class="btn btn-primary btn-lg" disabled={busy || !form.source || problems.length > 0 || !total || total > MAX_IMAGES} onclick={onstart}>
        {t().generate.start(total)}
      </button>
    </div>
  {/snippet}

  {#snippet result()}
    <div class="examples">
      <div class="head">
        <h3>{t().generate.examplesTitle}</h3>
        {#if preview?.images.length}<span class="muted num">{t().generate.examplesCount(preview.images.length, preview.total)}</span>{/if}
        <span class="spacer"></span>
        {#if form.count}
          <button class="btn btn-sm btn-soft" title={t().generate.shuffleTitle} onclick={() => (form.seed = randomSeed())}><Shuffle />{t().generate.shuffle}</button>
        {/if}
      </div>
      {#if previewError}<p class="error">{previewError}</p>{/if}

      {#if first}
        <!-- The one thing to understand here: what is drawn but not in the caption is what gets learned. -->
        <div class="first">
          <span class="label-quiet">{t().generate.firstLead}</span>
          <dl>
            <dt>{t().generate.promptLine}</dt>
            <dd>{#each promptParts(first.prompt, first.caption) as part, i (i)}{i ? ', ' : ''}<span class:left-out={part.leftOut}>{part.text}</span>{/each}</dd>
            <dt>{t().generate.captionLine}</dt>
            <dd>
              {#if project.trigger && first.caption.startsWith(project.trigger)}
                <b>{project.trigger}</b>{first.caption.slice(project.trigger.length)}
              {:else}
                {first.caption}
              {/if}
            </dd>
          </dl>
          <p class="note">{t().generate.captionNote}</p>
        </div>
        <ul>
          {#each others as scene (scene.seed)}
            <li>
              <span class="frame" title="{scene.width}×{scene.height}"><span style:aspect-ratio="{scene.width} / {scene.height}" class:wide={scene.width > scene.height}></span></span>
              <span>{scene.content}</span>
            </li>
          {/each}
        </ul>
      {/if}
    </div>
  {/snippet}
</GenerateColumns>

<style>
  .choices {
    display: grid;
    gap: var(--space-2);
  }
  /* As in the training form: a choice says what it leads to. */
  .choice {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 2px;
    padding: 10px var(--space-3);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-lg);
    background: var(--bg);
    text-align: left;
    transition: border-color 0.12s;
  }
  .choice strong {
    font-family: var(--font-display);
    font-size: 14px;
  }
  .choice span {
    color: var(--text-2);
    font-size: var(--text-sm);
    line-height: 1.5;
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
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-1);
  }
  .line {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .short {
    width: 88px;
  }
  .own {
    white-space: pre;
    overflow-x: auto;
  }

  .examples {
    flex: 1;
    overflow-y: auto;
    padding: var(--space-4) var(--space-5) var(--space-5);
  }
  .examples > * {
    max-width: 860px;
  }
  .head {
    display: flex;
    align-items: center;
    gap: var(--space-3);
    min-height: 2rem;
  }
  .head h3 {
    font-size: var(--text-lg);
  }
  .spacer {
    flex: 1;
  }
  .first {
    margin-top: var(--space-3);
    padding: var(--space-4);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    background: var(--surface);
  }
  dl {
    display: grid;
    grid-template-columns: max-content minmax(0, 1fr);
    gap: var(--space-2) var(--space-4);
    margin-top: var(--space-2);
    line-height: 1.6;
  }
  dt {
    color: var(--text-2);
    font-size: var(--text-sm);
  }
  dd {
    font-family: var(--font-mono);
    font-size: var(--text-sm);
    overflow-wrap: anywhere;
  }
  dd b,
  .left-out {
    color: var(--accent);
  }
  dd b {
    font-weight: 600;
  }
  .note {
    margin-top: var(--space-2);
    color: var(--text-2);
    font-size: var(--text-sm);
  }
  ul {
    margin-top: var(--space-2);
  }
  li {
    display: grid;
    grid-template-columns: 26px 1fr;
    gap: var(--space-3);
    align-items: center;
    padding: 10px 0;
    font-family: var(--font-mono);
    font-size: var(--text-sm);
    line-height: 1.55;
    color: var(--text-2);
  }
  li + li {
    border-top: 1px solid var(--border);
  }
  /* The shape the picture will have. */
  .frame {
    display: grid;
    place-items: center;
    height: 26px;
  }
  .frame span {
    height: 24px;
    border: 1.5px solid var(--border-strong);
    border-radius: 3px;
  }
  .frame span.wide {
    height: auto;
    width: 24px;
  }
  .error {
    color: var(--danger);
    font-size: var(--text-sm);
  }
</style>
