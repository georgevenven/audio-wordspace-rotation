# Test of the original joint spectrogram and similarity display

This is a follow-up on the same 200 crow questions after the acoustic-description tests. It is exploratory. Render and score every row in every condition. Use Glimmer 1.5 and the official Meta INT4 projector. Keep the options, wording, display geometry, audio length, plot limits, color scale, and upper panel fixed across each relevant contrast. Ask for the best of the four choices using the same final-channel constrained score in every arm. No tuning from model responses.

* **spec** shows a detailed linear-frequency spectrogram. The lower panel is empty.
* **joint** keeps those exact upper pixels and adds the repository's centered cosine self-similarity image in the lower panel. The red, green, and blue channels represent layers 2, 4, and 6 of frozen SongMAE.
* **conventional** replaces the lower image with a log-mel self-similarity map from three temporal smoothing scales. Use identical centering, contrast scaling and color channels.
* **wrong** holds the upper panel fixed and adds a real neural similarity map from the next recording in the hash ordering. This measures whether the correspondence matters.
* **matrix** shows only the three-layer neural map.
* **blank** shows the same empty axes with no acoustic data.

The main question is whether joint beats spec. Compare paired differences, display the other controls, and retain negative results. A result on this description task need not generalize to syllable boundary annotation.
