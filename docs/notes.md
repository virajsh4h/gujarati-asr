1. switching from gemma to sravaani because its so much faster but also to genuinely beat sota.
2. ensuring the piepline is very unsloth like, and plug and play, so the same optimisations can essentially be run on any model (ofcourse architectures will differ with say an LLM like gemma4 vs something like sravaani or indic transcribe code).
3. designing the whole thing to comfortably fit on an 80gb a100.
4. shrutilip has the lowest number of columns -> only 4. and no speaker ids (which i was planning to use to sort and randomize)
5. basically there are no unks excpet in fleurs lmao.

6. for using ffmpeg (which is used for .m4a) -> which comes from kathbath which is the only dataset NOT in .wav... this wouldnt neccessarily happen if I was running this directly on the VM, but on mac which doesnt have all the data loaded, so we have to do STREAMING.