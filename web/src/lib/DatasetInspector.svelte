<script lang="ts">
  import { ArrowRight, Check, TriangleAlert } from '@lucide/svelte'
  import { fileUrl, splitTags, type api, type DatasetImage, type Project } from './api'
  import { SMALL_SIDE, constantAdvice, constantTags, countAdvice, countRange, kindNoun, kindTips } from './guidance'
  import { around, t } from './i18n/index.svelte'
  import TagChips from './TagChips.svelte'

  type TagEdit = Omit<Parameters<typeof api.editTags>[0], 'image_ids'>

  let {
    project,
    images,
    selectedImages,
    tagCounts,
    uncaptionedCount,
    smallCount,
    filterTags,
    ontoggletag,
    onfilterproblem,
    onedittags,
    onsetcaption,
    onaddtrigger,
  }: {
    project: Project
    images: DatasetImage[]
    selectedImages: DatasetImage[]
    tagCounts: [string, number][]
    uncaptionedCount: number
    smallCount: number
    filterTags: string[]
    ontoggletag: (tag: string) => void
    onfilterproblem: (problem: 'uncaptioned' | 'small') => void
    /** Edits the tags of every selected image. */
    onedittags: (body: TagEdit) => void
    onsetcaption: (image: DatasetImage, tags: string[]) => void
    onaddtrigger: () => void
  } = $props()

  // Batch edit inputs
  let batchAdd = $state('')
  let replaceFrom = $state('')
  let replaceTo = $state('')

  const isSmall = (image: DatasetImage) => Math.min(image.width, image.height) < SMALL_SIDE

  // Is the dataset ready to train on?
  const noun = $derived(kindNoun(project.kind))
  const tips = $derived(kindTips(project.kind))
  const count = $derived(countAdvice(project.kind, images.length))
  const constant = $derived(constantTags(project, images))
  const missingTrigger = $derived(
    project.trigger ? images.filter((i) => !splitTags(i.caption).includes(project.trigger)).length : 0,
  )
  const single = $derived(selectedImages.length === 1 ? selectedImages[0] : null)

  // For a multi-selection: tags on every selected image, and tags on only some of them.
  const sharedTags = $derived.by(() => {
    const counts = new Map<string, number>()
    for (const image of selectedImages) for (const tag of splitTags(image.caption)) counts.set(tag, (counts.get(tag) ?? 0) + 1)
    const all: string[] = []
    const some: string[] = []
    for (const [tag, count] of counts) (count === selectedImages.length ? all : some).push(tag)
    return { all, some }
  })

  function submitBatchAdd(position: 'start' | 'end') {
    const tags = splitTags(batchAdd)
    if (!tags.length) return
    onedittags({ add: tags, add_position: position })
    batchAdd = ''
  }

  function submitReplace() {
    if (!replaceFrom.trim() || !replaceTo.trim()) return
    onedittags({ replace: { [replaceFrom.trim()]: replaceTo.trim() } })
    replaceFrom = replaceTo = ''
  }
</script>

<!-- The selection -->
<section class="inspector">
  {#if single}
    <a class="preview" href={fileUrl(single.id)} target="_blank" rel="noreferrer" title={t().dataset.viewOriginal}>
      <img src={fileUrl(single.id)} alt={single.filename} />
    </a>
    <div class="meta">
      <span class="filename" title={single.filename}>{single.filename}</span>
      <span class="muted num" class:warn={isSmall(single)}>{single.width}×{single.height}</span>
    </div>

    <div class="panel-head">
      <span class="label-quiet">{t().dataset.tags}</span>
      <span class="muted num">{splitTags(single.caption).length}</span>
    </div>
    <TagChips
      tags={splitTags(single.caption)}
      onchange={(tags) => onsetcaption(single, tags)}
      suggestions={tagCounts.map(([tag]) => tag)}
    />
  {:else if selectedImages.length > 1}
    <h3>{t().dataset.selectedTitle(selectedImages.length)}</h3>

    <div class="panel-head"><span class="label-quiet">{t().dataset.sharedTags}</span></div>
    <TagChips tags={sharedTags.all} onremove={(tag) => onedittags({ remove: [tag] })} readonlyOrder />
    {#if sharedTags.some.length}
      <div class="panel-head"><span class="label-quiet">{t().dataset.someTags}</span></div>
      <TagChips tags={sharedTags.some} faded onremove={(tag) => onedittags({ remove: [tag] })} readonlyOrder />
    {/if}

    <div class="panel-head"><span class="label-quiet">{t().dataset.addToAll}</span></div>
    <input
      type="text"
      class="input input-sm mono"
      placeholder={t().dataset.commaSeparated}
      bind:value={batchAdd}
      onkeydown={(e) => e.key === 'Enter' && submitBatchAdd('end')}
    />
    <div class="row">
      <button class="btn btn-sm" disabled={!batchAdd.trim()} onclick={() => submitBatchAdd('start')}>{t().dataset.addFirst}</button>
      <button class="btn btn-sm" disabled={!batchAdd.trim()} onclick={() => submitBatchAdd('end')}>{t().dataset.addLast}</button>
    </div>

    <div class="panel-head"><span class="label-quiet">{t().dataset.replaceTitle}</span></div>
    <div class="row">
      <input type="text" class="input input-sm mono" placeholder={t().dataset.replaceFrom} bind:value={replaceFrom} />
      <ArrowRight class="arrow" />
      <input
        type="text"
        class="input input-sm mono"
        placeholder={t().dataset.replaceTo}
        bind:value={replaceTo}
        onkeydown={(e) => e.key === 'Enter' && submitReplace()}
      />
    </div>
    <div class="row">
      <button class="btn btn-sm" disabled={!replaceFrom.trim() || !replaceTo.trim()} onclick={submitReplace}>{t().dataset.replace}</button>
    </div>
  {:else}
    <h3>{t().dataset.title}</h3>
    <div class="facts">
      <div><span class="figure num">{images.length}</span><span class="muted">{t().dataset.factImages}</span></div>
      <div><span class="figure num">{tagCounts.length}</span><span class="muted">{t().dataset.factTags}</span></div>
      <div>
        <span class="figure num" class:warn={uncaptionedCount > 0}>{uncaptionedCount}</span>
        <span class="muted">{t().dataset.factUncaptioned}</span>
      </div>
    </div>
    {#if images.length}
      <div class="panel-head"><span class="label-quiet">{t().dataset.readyTitle}</span></div>
      <ul class="checks">
        <li class:bad={!count.ok}>
          {#if count.ok}<Check />{:else}<TriangleAlert />{/if}
          <span>{count.text}</span>
        </li>
        <li class:bad={uncaptionedCount > 0}>
          {#if uncaptionedCount}<TriangleAlert />{:else}<Check />{/if}
          <span>
            {#if uncaptionedCount}
              {t().dataset.uncaptionedWarn(uncaptionedCount)}
              <button class="link link-primary" onclick={() => onfilterproblem('uncaptioned')}>{t().common.showWhich}</button>
            {:else}
              {t().dataset.allCaptioned}
            {/if}
          </span>
        </li>
        {#if project.trigger}
          <li class:bad={missingTrigger > 0}>
            {#if missingTrigger}<TriangleAlert />{:else}<Check />{/if}
            <span>
              {#if missingTrigger}
                {@const [before, after] = around(t().dataset.missingTrigger(missingTrigger))}
                {before}<code>{project.trigger}</code>{after}
                <button class="link link-primary" onclick={onaddtrigger}>{t().common.addTriggerToAll}</button>
              {:else}
                {@const [before, after] = around(t().dataset.allHaveTrigger)}
                {before}<code>{project.trigger}</code>{after}
              {/if}
            </span>
          </li>
        {/if}
        {#if smallCount}
          <li class="bad">
            <TriangleAlert />
            <span>
              {t().dataset.smallWarn(smallCount, SMALL_SIDE)}
              <button class="link link-primary" onclick={() => onfilterproblem('small')}>{t().common.showWhich}</button>
            </span>
          </li>
        {/if}
        {#if constant.length}
          <li class="bad">
            <TriangleAlert />
            <span>
              {t().dataset.constantLead}
              <span class="constant">
                {#each constant.slice(0, 8) as tag (tag)}
                  <button class="mini-tag" class:active={filterTags.includes(tag)} onclick={() => ontoggletag(tag)}>{tag}</button>
                {/each}
                {#if constant.length > 8}<span class="muted">{t().dataset.andMore(constant.length)}</span>{/if}
              </span>
              {constantAdvice(project.kind)}
            </span>
          </li>
        {/if}
      </ul>

      <!-- With no images yet, the empty state in the centre says the same. -->
      <details class="tips" open={!count.ok}>
        <summary>{t().dataset.whatImages}</summary>
        <p>{t().dataset.usually(noun, countRange(project.kind))}</p>
        <ul>
          {#each tips as tip (tip)}<li>{tip}</li>{/each}
        </ul>
      </details>
    {/if}

    <p class="muted hint">{t().dataset.hint}</p>
    <dl class="keys">
      <dt><kbd class="kbd kbd-sm">Ctrl</kbd> + {t().dataset.click}</dt>
      <dd>{t().dataset.multiSelect}</dd>
      <dt><kbd class="kbd kbd-sm">Shift</kbd> + {t().dataset.click}</dt>
      <dd>{t().dataset.rangeSelect}</dd>
      <dt><kbd class="kbd kbd-sm">Ctrl</kbd> + <kbd class="kbd kbd-sm">A</kbd></dt>
      <dd>{t().dataset.selectAll}</dd>
      <dt><kbd class="kbd kbd-sm">Delete</kbd></dt>
      <dd>{t().dataset.deleteSelected}</dd>
    </dl>
  {/if}
</section>

<style>
  .inspector {
    min-height: 0;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
    padding: var(--space-4);
    overflow-y: auto;
    border-left: 1px solid var(--border);
  }
  .panel-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    margin-top: var(--space-3);
    font-size: var(--text-sm);
  }
  .panel-head:first-child {
    margin-top: 0;
  }
  h3 {
    font-size: var(--text-lg);
  }
  .hint {
    font-size: var(--text-sm);
    line-height: 1.7;
  }
  .warn {
    color: var(--warn);
  }

  .checks {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
    margin: 0;
    padding: 0;
    list-style: none;
    font-size: var(--text-sm);
    line-height: 1.6;
    color: var(--text-2);
  }
  .checks li {
    display: grid;
    grid-template-columns: 14px 1fr;
    gap: var(--space-2);
  }
  .checks li > :global(svg) {
    width: 14px;
    height: 14px;
    margin-top: 3px;
    color: var(--ok);
  }
  .checks li.bad {
    color: var(--text);
  }
  .checks li.bad > :global(svg) {
    color: var(--warn);
  }
  .checks code {
    font-family: var(--font-mono);
  }
  .constant {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-1);
    margin: var(--space-1) 0;
  }
  .mini-tag {
    padding: 0 6px;
    border-radius: 4px;
    background: var(--surface-2);
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    line-height: 20px;
  }
  .mini-tag:hover {
    background: var(--border-strong);
  }
  .mini-tag.active {
    background: var(--accent-bg);
    color: var(--accent);
  }
  .tips {
    margin-top: var(--space-3);
    font-size: var(--text-sm);
  }
  .tips summary {
    cursor: pointer;
    color: var(--text-2);
    width: fit-content;
  }
  .tips p {
    margin: var(--space-2) 0;
  }
  .tips ul {
    margin: 0;
    padding-left: 1.2em;
    list-style: disc;
    color: var(--text-2);
    line-height: 1.7;
  }
  .tips li + li {
    margin-top: var(--space-1);
  }

  .preview {
    display: block;
    background: var(--bg);
    border-radius: var(--radius);
    overflow: hidden;
    flex: none;
  }
  .preview img {
    display: block;
    width: 100%;
    max-height: 380px;
    object-fit: contain;
  }
  .meta {
    display: flex;
    justify-content: space-between;
    gap: var(--space-2);
    font-size: var(--text-sm);
  }
  .filename {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .row {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .row :global(.arrow) {
    width: 14px;
    height: 14px;
    flex: none;
    color: var(--text-3);
  }

  .facts {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: var(--space-2);
    margin: var(--space-2) 0;
  }
  .facts div {
    display: flex;
    flex-direction: column;
    font-size: var(--text-sm);
  }
  .figure {
    font-family: var(--font-display);
    font-size: 26px;
    font-weight: 650;
    line-height: 1.2;
  }
  .keys {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: var(--space-2) var(--space-3);
    margin-top: var(--space-3);
    font-size: var(--text-sm);
    color: var(--text-2);
    align-items: center;
  }
</style>
