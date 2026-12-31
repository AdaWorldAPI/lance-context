# This branch: the core on Lance 15

`main` of this fork is an unchanged mirror of lance-format/lance-context. That is
built on Lance 14, DataFusion 54 and Arrow 58, with modified copies of eleven of
their crates in `vendor/`. A program that also uses Lance 15 would carry two
DataFusions.

This branch is `lance-context-core` and `lance-context-api` on the plain releases of
Lance 15, DataFusion 55 and Arrow 59. The other crates are still in the tree but not
in the workspace, and don't build here. It is not meant to be merged into `main`:
when upstream moves to Lance 15, use `main` again and delete it.

## What had to change

Lance 15 gives each write-ahead log a directory of its own (`_{id}_mem_wal`) and
refuses a merge that doesn't name the log it came from. Every path into a log now
asks the table for that id. An empty id stands for the
old directory; no table written by Lance 14 has been tried with this branch.

## What it does without

These were offered only by the modified copies:

- limits on the memory native reads and writes may take, and waiting for cancelled
  work to end before that memory is free again
- the metrics feature
- compression of a single long text; it is stored as it is and takes more space
- empty field names in variant documents: refused with an error
- Azure: a failed registration is removed by a batch request, not a single DELETE

## Tests

`cargo test -p lance-context-core --no-default-features`

Ten tests fail, all for the reasons above:

| Reason | Tests |
|---|---|
| memory limits | `staged_wal_discarded_scheduler_request_keeps_budget_until_physical_io_ends`, `staged_wal_real_multipart_writer_error_joins_abort_cleanup_before_budget_release`, `owned_group_preparation_releases_allowance_only_after_native_readers_join` |
| compression | `sparse_large_text_stays_compressed_across_migration_and_append`, `large_text_and_binary_singletons_stay_compressed_and_readable` |
| empty field names | `accepts_upstream_json_arrays_literal_keys_and_empty_batches`, `type_drift_keeps_sibling_text_shredded_and_preserves_every_original_type`, `nested_and_literal_text_paths_are_searchable`, `projected_paths_match_whole_value_for_mixed_shapes_and_literal_keys` |
| Azure | `ambiguous_azure_put_does_not_start_read_and_attempts_cleanup` |

Removed, because they test the modified copies themselves:
`tests/wal_append_diagnostics.rs` and, in `staging_cancellation_tests.rs`,
`staged_wal_internal_error_or_panic_joins_discarded_cpu_and_retains_budget`,
`staged_wal_cpu_scopes_join_nested_work_and_isolate_concurrent_operations`,
`staged_wal_scoped_async_children_propagate_cpu_and_keep_request_groups_separate`,
`staged_wal_unpolled_async_child_drops_payload_before_releasing_group`. Three tests of
metrics only build with the metrics feature.

Two expectations changed with Lance 15: a merged index carries the current version
(whether it was reused is shown by the rows read, in `tests/native_btree_reuse.rs`),
and an unreadable index is reported as such.
