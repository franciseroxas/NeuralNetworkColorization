import os
import cv2 
import numpy as np
import copy

if(os.path.exists("dataset") == False):
    os.mkdir("dataset")

if(os.path.exists("dataset_bw") == False):
    os.mkdir("dataset_bw")

blankImg = np.zeros((256, 256, 3)) + 255
for i in range(155, 217):
    for j in range(1, 56):
        blankImg = blankImg * 0 + 255 #Full white img
        
        chapterNumber = str(i)
        chapterNumber = chapterNumber.zfill(4)

        pageNumber = str(j)
        pageNumber = pageNumber.zfill(3)

        print(chapterNumber + "/" + str(i)+"-"+str(j)+".png")
        
        try:
            #save the original image so that the image can be cropped with PIL
            img = cv2.imread(chapterNumber + "/" + str(i)+"-"+str(j)+".png")
            
            if(img.shape[0] >= img.shape[1]):
                newHeight = int(img.shape[1] / img.shape[0] * 256)
                newWidth = 256
            else:
                newHeight = 256
                newWidth = int(img.shape[0] / img.shape[1] * 256)
            
            #Resize the image to new height by 256
            img = cv2.resize(img, dsize = (newHeight, newWidth), interpolation=cv2.INTER_AREA)
            blankImg[0:img.shape[0], 0:img.shape[1], 0:img.shape[2]] = img
            img = blankImg.astype('uint8')

            cv2.imwrite("dataset/"+chapterNumber+"-"+pageNumber+"_clr.png", img)
            #Save the bw image
            cv2.imwrite("dataset_bw/"+chapterNumber+"-"+pageNumber+"_bw.png", cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        except Exception as e:
            print(e)
            continue
