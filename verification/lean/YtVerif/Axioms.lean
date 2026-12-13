import YtVerif

/-! Lists the axioms behind each headline theorem; `sorryAx` must never appear. -/
open YtVerif
#print axioms SplitAudio.split_flatten
#print axioms SplitAudio.split_length_le
#print axioms SplitAudio.split_dropLast_length
#print axioms SplitAudio.pickGap_right_le
#print axioms Windows.every_segment_covered
#print axioms Windows.anchors_spaced
#print axioms Windows.group_nonempty
#print axioms Windows.group_bounded
#print axioms Filter.filter_sublist
#print axioms Filter.counts_conserved
#print axioms Filter.no_marker_in_output
#print axioms Filter.repeats_survive_around_marker
#print axioms Filter.not_idempotent
#print axioms Filter.fixed_no_long_run
#print axioms Moments.loop_eq_foldl
#print axioms Moments.select_correct
#print axioms Counts.partition
#print axioms Counts.no_block_no_deferred
#print axioms Counts.blocked_at_most_once
#print axioms Selection.go_sound
#print axioms Selection.go_nodup
#print axioms Selection.go_complete
#print axioms Selection.go_best
#print axioms Bisect.bisect_sorted
#print axioms Bisect.slice_sorted
#print axioms Bisect.slice_unsorted_leaks
#print axioms Search.independent_of_extra
#print axioms Search.attribution
#print axioms Search.no_group_lost
#print axioms Search.results_distinct
#print axioms Search.every_segment_searchable
#print axioms Search.filter_meets_contract
#print axioms Search.duplicate_ids_mix_videos
#print axioms Search.negative_start_is_dropped
