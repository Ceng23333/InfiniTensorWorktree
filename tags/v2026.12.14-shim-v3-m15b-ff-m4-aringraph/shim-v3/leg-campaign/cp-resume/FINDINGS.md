# FINDINGS (cp-profile-8b-resume)

F-M9-29: same-tree observe drift 37.1675→38.1339 (+2.6%, identical md5 8ba7812a, minutes apart) exceeds the 2% metric gate — gate tighter than noise. Tiebreaker protocol adopted: on gate fail, run ONE reverted-tree observe; if it also reads >baseline×1.02 → drift confirmed, reject kept, then autohelix_baseline_reproduce re-absorbs drift; only a within-band reverted read stands as true regression.
