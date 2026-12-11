"""Three image-derived channels: yellow contrast, white contrast, road edges."""
import cv2
import numpy as np
cv2.setNumThreads(1)

VERSION='lane_maps_v1'


def lane_maps(rgb):
    rgb=np.asarray(rgb,dtype=np.uint8)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    values=rgb.astype(np.float32)
    yellow=np.maximum(0,np.minimum(values[:,:,0],values[:,:,1])-values[:,:,2]).astype(np.uint8)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
    yellow=cv2.morphologyEx(yellow,cv2.MORPH_TOPHAT,kernel).astype(np.float32)
    yellow[(hsv[:,:,0]<15)|(hsv[:,:,0]>40)]=0
    white=(hsv[:,:,2].astype(np.float32)*(1-hsv[:,:,1].astype(np.float32)/255)).astype(np.uint8)
    white=cv2.morphologyEx(white,cv2.MORPH_TOPHAT,kernel).astype(np.float32)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    edges=cv2.Canny(gray,40,100).astype(np.float32)
    result=np.stack([np.clip(yellow*4,0,255),np.clip(white*3,0,255),edges],axis=-1).astype(np.uint8)
    result[:16]=0
    return result
