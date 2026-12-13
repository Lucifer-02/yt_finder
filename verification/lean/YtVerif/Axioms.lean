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
