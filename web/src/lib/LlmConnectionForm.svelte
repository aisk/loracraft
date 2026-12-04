<!-- Where the vision LLM that writes captions is: endpoint, model and key. -->
<script lang="ts">
  import { t } from './i18n/index.svelte'

  let {
    baseUrl = $bindable(),
    model = $bindable(),
    apiKey = $bindable(),
  }: { baseUrl: string; model: string; apiKey: string } = $props()
</script>

<div class="llm-fields">
  <label><span>{t().settings.baseUrl}</span><input type="text" class="input input-sm" placeholder="http://localhost:11434/v1" bind:value={baseUrl} /></label>
  <label><span>{t().settings.model}</span><input type="text" class="input input-sm" placeholder="qwen2.5vl:7b" bind:value={model} /></label>
  <label><span>{t().settings.apiKey}</span><input type="text" class="input input-sm" placeholder={t().settings.apiKeyPlaceholder} bind:value={apiKey} /></label>
</div>

<style>
  /* Labels as wide as the longest one; inside a two-column grid, use its columns instead (subgrid). */
  .llm-fields {
    display: grid;
    grid-template-columns: max-content 1fr;
    align-items: center;
    gap: var(--space-2) var(--space-3);
  }
  label {
    display: contents;
  }
  span {
    color: var(--text-2);
  }
  input {
    font-family: var(--font-mono);
    font-size: var(--text-sm);
  }
</style>
