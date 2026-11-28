'use client';
import {
  SearchDialog,
  SearchDialogClose,
  SearchDialogContent,
  SearchDialogHeader,
  SearchDialogIcon,
  SearchDialogInput,
  SearchDialogList,
  SearchDialogOverlay,
  type SharedProps,
} from 'fumadocs-ui/components/dialog/search';
import { useDocsSearch } from 'fumadocs-core/search/client';
import { create } from 'zbsearch';
import { createSearchTokenizer } from '@/lib/search-tokenizer';

function initDB() {
  return create({
    schema: { _: 'string' },
    components: { tokenizer: createSearchTokenizer() },
  });
}

export default function StaticSearchDialog(props: SharedProps) {
  // Search options must be set here: in a static export the server-side options never run.
  const search = useDocsSearch({ type: 'static', initDB, search: { threshold: 0, tolerance: 0 } });

  return (
    <SearchDialog {...search} {...props}>
      <SearchDialogOverlay />
      <SearchDialogContent>
        <SearchDialogHeader>
          <SearchDialogIcon />
          <SearchDialogInput />
          <SearchDialogClose />
        </SearchDialogHeader>
        <SearchDialogList />
      </SearchDialogContent>
    </SearchDialog>
  );
}
