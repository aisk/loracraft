<!-- LoRAs drawn with on top of the model: which ones, how strongly, and the words that call them up. -->
<script lang="ts">
  import { Plus, X } from '@lucide/svelte'
  import type { Architecture, LoraFile } from './api'
  import { MAX_LORAS, samePath, type FormLora } from './generation'
  import { t } from './i18n/index.svelte'

  let {
    picked = $bindable(),
    architecture,
    loras,
  }: {
    /** Those of other architectures stay in the list, unseen, for when the user goes back to such a model. */
    picked: FormLora[]
    architecture: Architecture
    loras: LoraFile[]
  } = $props()

  const usable = $derived(loras.filter((lora) => lora.architecture === architecture))
  const shown = $derived(picked.filter((lora) => lora.architecture === architecture))
  const fileOf = (path: string) => usable.find((lora) => samePath(lora.path, path))
  const free = $derived(usable.filter((lora) => !shown.some((p) => samePath(p.path, lora.path))))

  function add(path: string) {
    if (path) picked = [...picked, { path, weight: 1, architecture }]
  }
</script>

{#each shown as lora (lora.path)}
  {@const file = fileOf(lora.path)}
  <div class="lora">
    <div class="line">
      <span class="name" title={lora.path}>{file?.name ?? lora.path}</span>
      <label title={t().generate.loraStrength}>
        <span class="sr-only">{t().generate.loraStrength}</span>
        <input class="input input-sm num" type="number" min="-2" max="2" step="0.1" bind:value={lora.weight} />
      </label>
      <button
        class="btn btn-ghost btn-sm btn-square"
        title={t().generate.loraRemove}
        aria-label={t().generate.loraRemove}
        onclick={() => (picked = picked.filter((p) => p !== lora))}
      ><X /></button>
    </div>
    {#if !file}
      <p class="help warn">{t().generate.loraMissing}</p>
    {:else if file.tags.length}
      <p class="help">{t().generate.loraTags} <span class="tags">{file.tags.join(', ')}</span></p>
    {/if}
  </div>
{/each}
{#if free.length && shown.length < MAX_LORAS}
  <label class="more">
    <Plus />
    <select class="select select-sm" aria-label={t().generate.loraAdd} value="" onchange={(e) => (add(e.currentTarget.value), (e.currentTarget.value = ''))}>
      <option value="">{t().generate.loraAdd}</option>
      {#each free as lora (lora.path)}<option value={lora.path}>{lora.name}</option>{/each}
    </select>
  </label>
{/if}
<p class="help">{usable.length ? t().generate.loraHelp : t().generate.loraNone}</p>

<style>
  .lora {
    display: grid;
    grid-template-columns: minmax(0, 1fr); /* long file names are cut, not pushed out */
    gap: var(--space-1);
  }
  .line {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .name {
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-weight: 550;
  }
  .line .input {
    width: 76px;
  }
  .tags {
    font-family: var(--font-mono);
    color: var(--text);
    user-select: text;
    overflow-wrap: anywhere;
  }
  .warn {
    color: var(--warn);
  }
  .more {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .more :global(svg) {
    width: 15px;
    height: 15px;
    flex: none;
  }
  .more .select {
    flex: 1;
    min-width: 0;
  }
</style>
