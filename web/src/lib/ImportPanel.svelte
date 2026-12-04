<script lang="ts">
  import { t } from './i18n/index.svelte'
  import { examplePath } from './paths'

  let {
    open,
    busy,
    onupload,
    onimportfolder,
  }: {
    open: boolean
    busy: boolean
    onupload: (files: File[]) => void
    onimportfolder: (path: string) => void
  } = $props()

  let folderPath = $state('')
  let fileInput: HTMLInputElement
</script>

{#if open}
  <div class="import-bar">
    <button class="btn btn-sm" onclick={() => fileInput.click()}>{t().dataset.chooseFiles}</button>
    <span class="muted">{t().dataset.orFolder}</span>
    <input type="text" class="input input-sm path" placeholder={examplePath('datasets', 'my-character')} bind:value={folderPath} />
    <button class="btn btn-sm" disabled={!folderPath.trim() || busy} onclick={() => onimportfolder(folderPath.trim())}>{t().dataset.importFolder}</button>
    <span class="muted note">{t().dataset.sidecarNote}</span>
  </div>
{/if}
<input bind:this={fileInput} type="file" multiple accept="image/*,.txt" hidden onchange={() => onupload([...(fileInput.files ?? [])])} />

<style>
  .import-bar {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    flex: none;
    margin: 0 var(--space-4) var(--space-2);
    padding: var(--space-3);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    font-size: var(--text-sm);
    flex-wrap: wrap;
  }
  .path {
    flex: 1;
    min-width: 200px;
    font-family: var(--font-mono);
  }
  .note {
    flex-basis: 100%;
  }
</style>
