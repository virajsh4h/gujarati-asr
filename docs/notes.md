1. switching from gemma to sravaani because its so much faster but also to genuinely beat sota.
2. ensuring the piepline is very unsloth like, and plug and play, so the same optimisations can essentially be run on any model (ofcourse architectures will differ with say an LLM like gemma4 vs something like sravaani or indic transcribe code).
3. designing the whole thing to comfortably fit on an 80gb a100.
4. shrutilip has the lowest number of columns -> only 4. and no speaker ids (which i was planning to use to sort and randomize)
5. basically there are no unks excpet in fleurs lmao.

6. for using ffmpeg (which is used for .m4a) -> which comes from kathbath which is the only dataset NOT in .wav... this wouldnt neccessarily happen if I was running this directly on the VM, but on mac which doesnt have all the data loaded, so we have to do STREAMING.

7. I am now creating a simple firewall that essentially not only ensures speakers in train are not in eval so that we can ensure that out model is actually generalising and not overfitting and that it wont fail on new data... but we also remove duplicates and ensure data hygiene.

8. we are using manifest to run filters on the valid / test splits and checking which speakers are in both, what exactsentences / audio clips are in both... and removing that from train.... I think this will be a good test of true generalisation and not overfitting + reading NeMo and some other ASR blogs, looks like this is what top labs do.

9. running a small check on the eval file using for loop, 32 speakers from indic voices valid are also in train... checking what that is now.

12. capping T * U via max_duration=12.0 — where the longest clip in the entire dataset is 146 tokens instead of 244 — beat encoder checkpointing hands down.