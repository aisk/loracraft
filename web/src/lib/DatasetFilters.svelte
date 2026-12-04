<script lang="ts">
  import { Search, TriangleAlert } from '@lucide/svelte'
  import { SMALL_SIDE } from './guidance'
  import { t } from './i18n/index.svelte'

  type Problem = '' | 'uncaptioned' | 'small'

  let {
    imageCount,
    tagCounts,
    uncaptionedCount,
    smallCount,
    filterTags,
    filterProblem,
    ontoggletag,
    onfilterproblem,
  }: {
    imageCount: number
    tagCounts: [string, number][]
    uncaptionedCount: number
    smallCount: number
    filterTags: string[]
    filterProblem: Problem
    ontoggletag: (tag: string) => void
    onfilterproblem: (problem: Problem) => void
  } = $props()

  let tagSearch = $state('')

  const visibleTagCounts = $derived(
    tagSearch ? tagCounts.filter(([tag]) => tag.toLowerCase().includes(tagSearch.trim().toLowerCase())) : tagCounts,
  )
</script>

<!-- What is in the captions, and what needs attention -->
<section class="filters">
  {#if uncaptionedCount || smallCount}
    <div class="panel-head"><span class="label-quiet">{t().dataset.needsAttention}</span></div>
    {#if uncaptionedCount}
      <button
        class="issue"
        class:active={filterProblem === 'uncaptioned'}
        onclick={() => onfilterproblem(filterProblem === 'uncaptioned' ? '' : 'uncaptioned')}
      >
        <TriangleAlert /><span>{t().dataset.uncaptioned}</span><span class="num">{uncaptionedCount}</span>
      </button>
    {/if}
    {#if smallCount}
      <button
        class="issue"
        class:active={filterProblem === 'small'}
        onclick={() => onfilterproblem(filterProblem === 'small' ? '' : 'small')}
      >
        <TriangleAlert /><span>{t().dataset.small(SMALL_SIDE)}</span><span class="num">{smallCount}</span>
      </button>
    {/if}
  {/if}

  <div class="panel-head">
    <span class="label-quiet">{t().dataset.tags}</span>
    <span class="muted num">{t().dataset.tagKinds(tagCounts.length)}</span>
  </div>
  <label class="input input-sm">
    <Search />
    <input type="search" placeholder={t().dataset.findTag} bind:value={tagSearch} />
  </label>
  <div class="tag-list">
    {#each visibleTagCounts as [tag, count] (tag)}
      <!-- The bar shows how much of the dataset carries the tag. -->
      <button
        class="tag-row"
        class:active={filterTags.includes(tag)}
        style:--share="{(count / imageCount) * 100}%"
        onclick={() => ontoggletag(tag)}
      >
        <span class="tag-name">{tag}</span>
        <span class="num">{count}</span>
      </button>
    {:else}
      <p class="muted hint">{imageCount ? t().dataset.noMatchingTags : t().dataset.tagsEmpty}</p>
    {/each}
  </div>
</section>

<style>
  .filters {
    min-height: 0;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
    padding: var(--space-4);
    overflow-y: auto;
    border-right: 1px solid var(--border);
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

  .issue {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    padding: 6px var(--space-2);
    border-radius: var(--radius);
    background: color-mix(in oklab, var(--warn) 12%, transparent);
    color: var(--warn);
    font-size: var(--text-sm);
    text-align: left;
  }
  .issue span:first-of-type {
    flex: 1;
  }
  .issue :global(svg) {
    width: 14px;
    height: 14px;
    flex: none;
  }
  .issue.active {
    outline: 1.5px solid var(--warn);
  }

  .filters :global(label.input svg) {
    width: 14px;
    height: 14px;
    opacity: 0.5;
  }
  .tag-list {
    flex: 1;
    min-height: 80px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 1px;
    margin-right: calc(-1 * var(--space-2));
    padding-right: var(--space-2);
  }
  .tag-row {
    position: relative;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: var(--space-2);
    height: 26px;
    padding: 0 var(--space-2);
    border-radius: 6px;
    text-align: left;
    font-size: var(--text-sm);
    color: var(--text-3);
    flex: none;
    overflow: hidden;
  }
  .tag-row::before {
    content: '';
    position: absolute;
    inset: 0 auto 0 0;
    width: var(--share);
    background: color-mix(in oklab, var(--text) 7%, transparent);
    border-radius: 6px;
  }
  .tag-row > * {
    position: relative;
  }
  .tag-row:hover::before {
    background: color-mix(in oklab, var(--text) 13%, transparent);
  }
  .tag-row.active {
    color: var(--accent);
  }
  .tag-row.active::before {
    background: var(--accent-bg);
  }
  .tag-name {
    font-family: var(--font-mono);
    color: var(--text);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .tag-row.active .tag-name {
    color: inherit;
  }
  .hint {
    font-size: var(--text-sm);
    line-height: 1.7;
  }
</style>
