# MaRTiNE (Magenta RealTime Numerical Explorer)

A single, version-toggleable tool for exploring embedding-space
"numerical prompting" with Google's Magenta RealTime, versions 1 (MRT1)
and 2 (MRT2), with a Tkinter GUI that lets you set up a sweep ("survey") 
over any of the generation parameters by specifying, per parameter:

- a fixed value
- an arbitrary list of values ("5, 10, 17.5")
- a range with a step increment ("0-768 step 1", "5-10 step 0.2")
        (not offered for Text prompt, since a numeric range doesn't apply)

Watch griffonage.com or griffonagedotcom.wordpress.com for instructions,
audio examples, and further development details.