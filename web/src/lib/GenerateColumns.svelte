<!-- The answers on the left with what to do next below them, and what will come of it on the right. -->
<script lang="ts">
  import type { Snippet } from 'svelte'

  let { answers, actions, result }: { answers: Snippet; actions: Snippet; result: Snippet } = $props()
</script>

<div class="columns">
  <div class="left">
    <div class="form">{@render answers()}</div>
    <div class="actions">{@render actions()}</div>
  </div>
  <div class="result">{@render result()}</div>
</div>

<style>
  .columns {
    flex: 1;
    display: grid;
    grid-template-columns: clamp(300px, 34%, 420px) minmax(0, 1fr);
    min-height: 0;
  }
  .left {
    display: flex;
    flex-direction: column;
    min-height: 0;
    background: var(--surface);
    border-right: 1px solid var(--border);
  }
  .form {
    flex: 1;
    overflow: hidden auto;
    padding: var(--space-4);
    display: flex;
    flex-direction: column;
    gap: var(--space-5);
  }
  .form :global(section) {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
  }
  .left :global(h3) {
    font-size: 15px;
  }
  .left :global(.help) {
    margin: 0;
    color: var(--text-2);
    font-size: var(--text-sm);
    line-height: 1.6;
  }
  .left :global(.warn) {
    color: var(--warn);
  }
  .left :global(.error) {
    color: var(--danger);
    font-size: var(--text-sm);
    overflow-wrap: anywhere;
  }
  .form :global(summary) {
    color: var(--text-2);
    font-size: var(--text-sm);
  }
  .actions {
    flex: none;
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
    padding: var(--space-3) var(--space-4) var(--space-4);
    border-top: 1px solid var(--border);
  }
  .actions :global(.row) {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-2);
  }
  .result {
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
  }
  @container generate (max-width: 640px) {
    .columns {
      display: block;
      overflow-y: auto;
    }
    .left {
      border-right: none;
    }
    .form {
      overflow: visible;
    }
    .actions {
      border-bottom: 1px solid var(--border);
    }
  }
</style>
