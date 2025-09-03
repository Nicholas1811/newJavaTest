# cs102-opencv

create maven project and clone this repo. then do mvn clean install to recompile.

do mvn javafx:run on terminal in project folder

In OpenCVFaceRecognizer.java file

### Threshold Explanation

1. **Cosine Threshold (`cosineThreshold = 0.4`)**:
   - **Higher value**: Requires vectors to be *more similar* (closer to 1) to be considered similar.
     - Example: A threshold of `0.8` means vectors must be almost identical.
   - **Lower value**: Allows more vectors to be considered similar, even if they're less similar.
     - Example: A threshold of `0.2` would accept vectors with a greater range of similarity.

2. **L2 Threshold (`l2Threshold = 1.00`)**:
   - **Higher value**: Allows vectors that are farther apart to be considered similar.
     - Example: A threshold of `2.0` allows vectors with greater distance to match.
   - **Lower value**: Requires vectors to be closer together to be considered similar.
     - Example: A threshold of `0.5` means only very close vectors are considered similar.

3. **AlphaCosine (`alphaCosine = 0.5`)**:
   - **Higher value**: Increases the influence of cosine similarity when combined with other factors.
     - Example: `alphaCosine = 0.8` means cosine similarity plays a larger role in the decision.
   - **Lower value**: Decreases the influence of cosine similarity in any combined calculation.
     - Example: `alphaCosine = 0.2` means cosine similarity has less impact.




For SFace to recognize your face in the picture/video, add "{number_after_last}.{yourname}.jpg" in training folder. 
Eg, if there are "1-darren.jpg, 2-dzaki.jpg" in the training folder, you add "3-{yourname}.jpg" into the folder.

If encountered:
#Caused by: java.lang.UnsatisfiedLinkError: 
#C:\Users\User\.javacpp\cache\opencv-4.11.0-1.5.12-windows-x86_64.jar\...\jniopencv_core.dll: Can't find dependent libraries
