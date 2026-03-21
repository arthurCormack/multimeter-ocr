# INSTRUCTIONS

## TASK:

The task is to write a program which reads two temperatures, which are presented one on top of the other.

The data consists of images at a frame rate of 10fps. Presented is a sample of these data points, with edge cases overly represented. The program should iterate through all available frames, and try to identify the temperatures. The program should output its readings in a `csv` file in the following format:

`time_s,t1_C,t2_C`
[timestamp],[temperature on top],[temperature on bottom]

where the timestamp is given by the frame number divided by 10.

The frame filenames are all all of the format `adj_frame_{frameno}`.

## Things to keep in mind:

- Not all frames show the full thermometer. If either temperature is not fully visible, the program should skip the frame.
- The program should prioritize avoiding errors.
- The position of the thermometer is not consistent. The program should always be able to find the two numbers.
- Some temperatures are negative. The program should be able to detect the minus sign.
- Some frames have the thermometer display blank/all `8`'s due to the thermometer timing out during the recording. The program should skip these.
- Some frames have numbers changing. The program should skip these.
- Many frames have signifigant shadows. The program needs to still be able to read the digits in most cases. However, again, if the program is unable to succesfully process the digit the frame should be skipped rather than giving an incorrect output.
- The temperature does not change very quickly. So, the program can use previous succesful readings to catch errors.
- The position of the decimal points does not move. So, the program does not need to read the decimal location, and can instead divide by 10.

Finally, the goal is to succesfully process the *majority* of frames without any errors. Bacause the samples presented are deliberately chosen overly represent more difficult cases, the desired success criterion for the task is: `>=60%` of frames read correctly, `<=2.5%` of reported readings incorrect.

Good luck!

