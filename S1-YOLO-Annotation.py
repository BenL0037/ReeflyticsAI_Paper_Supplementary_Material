#Description: Annotates images with custom-labeled bounding boxes to prepare training dataset for model training.
import os
import cv2
import numpy as np

#Global variables
folder_path = "PATH/TO/IMAGE/DATASET"
annotation_folder = "PATH/TO/LABEL/DATASET"
window_name = "YOLO Annotator"

#Original Variables for drawing
pt1 = (-1, -1)
pt2 = (-1, -1)
topLeft_clicked = False
botRight_clicked = False
current_image = None 
drawing_image = None
drawing_in_progress = False



def draw_existing_annotations():
    global drawing_image, current_image, annotations_result, window_name
    if current_image is None:
        return

    drawing_image = current_image.copy() 

    #Re-draw all confirmed annotations
    current_image_height, current_image_width, _ = current_image.shape
    for class_id, center_x, center_y, normalized_width, normalized_height in annotations_result:
        
        #Convert YOLO normalized coordinates back to pixel coordinates
        x_center = int(center_x * current_image_width)
        y_center = int(center_y * current_image_height)
        width = int(normalized_width * current_image_width)
        height = int(normalized_height * current_image_height)
 
        x1 = int(x_center - width / 2)
        y1 = int(y_center - height / 2)
        x2 = int(x_center + width / 2)
        y2 = int(y_center + height / 2)

        cv2.rectangle(drawing_image, (x1, y1), (x2, y2), (0, 255, 0), 2) # Draw in green
        if int(y1-33)>=0:
            cv2.putText(drawing_image, str(int(class_id)),(int(x2-22), int(y1) - 5),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
            cv2.rectangle(drawing_image,(int(x2-24),int(y1-33)),(int(x2),int(y1)),(0,255,0),2)
        else:
            cv2.putText(drawing_image, str(int(class_id)),(int(x2-22), int(y1) + 27),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
            cv2.rectangle(drawing_image,(int(x2-24),int(y1)),(int(x2),int(y1+33)),(0,255,0),2)
    cv2.imshow(window_name, drawing_image)

#Mouse Callback
def mouse_and_keyboard(event,x,y,flags,param):
    global current_image_path,annotations_made,annotations_result,folder_path,annotation_folder,all_image_files,window_name,pt1,pt2
    global topLeft_clicked,botRight_clicked,drawing_image,current_image,drawing_in_progress

    
    if current_image is not None:

        #If left button is clicked
        if event==cv2.EVENT_LBUTTONDOWN:
            
            #If top left point has not been clicked, start drawing rectangle
            if topLeft_clicked == False:
                pt1 = (x,y)
                topLeft_clicked = True
                drawing_in_progress = True
                cv2.circle(drawing_image,(pt1[0],pt1[1]),2,(0,0,255),-1)

            ###If top one rectangle has been drawn but not confirmed, draw another rectangle
            elif topLeft_clicked == True and botRight_clicked == True:
                pt1 = (x,y)
                botRight_clicked = False
                drawing_in_progress = True
                cv2.circle(drawing_image,(pt1[0],pt1[1]),2,(0,0,255),-1)

        #Draw a rectangle for every mouse movement. Simulate dragging
        elif event==cv2.EVENT_MOUSEMOVE:
            if drawing_in_progress == True:
                pt2 = (x,y)
                draw_existing_annotations()
                cv2.rectangle(drawing_image,pt1,pt2,(0,0,255),1) 

        #End drawing of rectangle, wait for confirmation
        elif event == cv2.EVENT_LBUTTONUP:
            if drawing_in_progress:
                pt2 = (x, y) 
                drawing_in_progress = False
                botRight_clicked = True 
                draw_existing_annotations() 
                cv2.rectangle(drawing_image,pt1,pt2,(0,0,255),1)
    
                    
    else: 
        print("Error: current_image is not loaded.")
        return
            
    if drawing_image is not None:              
        cv2.imshow(window_name,drawing_image)

#Main Function
def YOLO_Annotate():
    global current_image_path,annotations_made,annotations_result,folder_path,annotation_folder,all_image_files,window_name,pt1,pt2
    global topLeft_clicked,botRight_clicked,drawing_image,current_image,drawing_in_progress
    all_image_files = []
    annotations_made = False
    annotations_result = []
    current_image_path = ""

    
    ###Starting text
    print('This is an annotation software designed to annotate images for training data for a YOLO model.')
    print(f'Currently displaying images from {folder_path}')
    print(f'Saving annotations to {annotation_folder}.')
    print('Press C to confirm bounding boxes and move on to drawing another rectangle')
    print('Press R to reset annotations from the current image')
    print('Press N to go to the next image and save the annotations of the previous image')
    print('Press S to skip the current image without annotations.')
    print('Press P to go to the previous image.')
    print('Press Z to undo the last annotation.')
    print('Press Esc to close out of this annotating application')
    
    
    

    ###Create a list of all images in a file
    for filename in os.listdir(folder_path):
        if filename.endswith((".jpg", ".jpeg", ".png")):
        
            image_path = os.path.join(folder_path,filename)
            all_image_files.append(image_path)
            
    current_image_num = 0

    #Initiate Window
    cv2.namedWindow('YOLO Annotator')
    cv2.setMouseCallback('YOLO Annotator',mouse_and_keyboard)


    ##Annotation
    while current_image_num < len(all_image_files):
        current_image_path = all_image_files[current_image_num]
        annotations_made = False
        annotations_result = []

        current_image = cv2.imread(current_image_path)

        if current_image is None:
            print(f"Failed to load image: {current_image_path}")
            current_image_num += 1
            continue

        current_image_basename = os.path.basename(current_image_path)
        annotation_file = f'{os.path.splitext(current_image_basename)[0]}.txt'
        annotation_file_path = os.path.join(annotation_folder, annotation_file)

        #Saves all previous annotations
        if os.path.exists(annotation_file_path):
            try:
                with open(annotation_file_path, 'r') as f:
                    for line in f:
                        parts = list(map(float, line.strip().split()))
                        if len(parts) == 5: # class_id, center_x, center_y, width, height
                            # Append the loaded annotation as a tuple
                            annotations_result.append(tuple(parts))
                print(f"Loaded existing annotations for {os.path.basename(current_image_path)}")
            except Exception as e:
                print(f"Error loading annotations for {os.path.basename(current_image_path)}: {e}")



        drawing_image = current_image.copy()
        cv2.imshow(window_name,drawing_image)

        draw_existing_annotations()

        #Reset Locals
        pt1 = (-1, -1)
        pt2 = (-1, -1)
        topLeft_clicked = False
        botRight_clicked = False
        class_selected = False
        class_id = -1
        
        #Keyboard functions
        while not annotations_made:
            key = cv2.waitKey(1) & 0xFF
            
            #Press C to confirm annotation and save it to annotation result list
            if key==ord('c') or key==ord('C'):
                if topLeft_clicked and botRight_clicked:
                    cv2.rectangle(drawing_image,(pt1[0],pt1[1]),(pt2[0],pt2[1]),(0,255,0),2)
                    current_image_height,current_image_width,channels = current_image.shape

                    ###YOLO coords required for annotation
                    box_width = abs(pt2[0]-pt1[0]) ###Make sure positive
                    box_height = abs(pt2[1]-pt1[1]) ###Make sure positive
                    
                    center_x = ((pt1[0]+pt2[0])/2)/current_image_width
                    center_y = ((pt1[1]+pt2[1])/2)/current_image_height
                    normalized_width = box_width/current_image_width
                    normalized_height = box_height/current_image_height
                    
                    if class_selected:
                        annotations_result.append((class_id, center_x,center_y, normalized_width, normalized_height))
                        draw_existing_annotations()
                        pt1 = (-1, -1)
                        pt2 = (-1, -1)
                        topLeft_clicked = False
                        botRight_clicked = False
                        class_id = -1
                        class_selected=False
                    else:
                        print("Please select object class.")
                    ###Reset all points for a new rectangle 
                    ###One was already drawn and confirmed
                    
                ###Continue if 'C' is accidentally tapped
                elif not topLeft_clicked or not botRight_clicked:
                    continue
            elif key==ord('1'):
                class_id = 0
                class_selected=True
            elif key==ord('2'):
                class_id = 1
                class_selected=True
            elif key==ord('3'):
                class_id = 2
                class_selected=True
            elif key==ord('4'):
                class_id = 3
                class_selected=True
            elif key==ord('5'):
                class_id = 4
                class_selected=True
            elif key==ord('6'):
                class_id = 5
                class_selected=True
            elif key==ord('7'):
                class_id = 6
                class_selected=True
            elif key==ord('8'):
                class_id = 7
                class_selected=True
            elif key==ord('9'):
                class_id = 8
                class_selected=True
            elif key==ord('0'):
                class_id = 9
                class_selected=True
                
            #Reset all annotation in an image
            elif key==ord('r') or key==ord('R'):
                pt1 = (-1, -1)
                pt2 = (-1, -1)
                topLeft_clicked = False
                botRight_clicked = False
                drawing_image = current_image.copy() 
                cv2.imshow(window_name, drawing_image)
                annotations_result = [] ###Delete all annotations

                annotation_file = f'{os.path.splitext(os.path.basename(current_image_path))[0]}.txt'
                annotation_file_path = os.path.join(annotation_folder, annotation_file)
                if os.path.exists(annotation_file_path):
                    open(annotation_file_path, 'w').close()   ###Deletes current saved annotations in case i want to reset.
                        
                
            #Save annotations to txt file and move to next img
            elif key==ord('n') or key==ord('N'):
                annotations_made = True
                current_image_basename = os.path.basename(current_image_path)
                annotation_file = f'{os.path.splitext(current_image_basename)[0]}.txt'
                annotation_file_path = os.path.join(annotation_folder,annotation_file)


                if len(annotations_result) == 0:
                    print("Please make an annotation on the image")
                    continue
                    
                ###Saves annotations appended to the list of annotations_results
                with open(f'{annotation_file_path}', 'w') as f:
                    for ID,center_x,center_y,normalized_width,normalized_height in annotations_result:
                        f.write(f'{int(ID)} {center_x:.6f} {center_y:.6f} {normalized_width:.6f} {normalized_height:.6f} \n')

                print(f'Processed image {current_image_basename}. {current_image_num+1} out of {len(all_image_files)} completed.')
                current_image_num += 1 

            elif key==ord('s') or key==ord('S'):
                annotations_made = True
                current_image_basename = os.path.basename(current_image_path)
                if len(annotations_result) != 0:
                    print ('Not saving current annotations')
                    continue
                print(f'Skipped image {current_image_basename}. No .txt file saved. {current_image_num+1} out of {len(all_image_files)} completed.')
                current_image_num+=1
                
                
            ###Previous Image
            elif key==ord('p') or key==ord('P'):
                if current_image_num > 0:
                    annotations_made = True
                    current_image_basename = os.path.basename(current_image_path)
                    annotation_file = f'{os.path.splitext(current_image_basename)[0]}.txt'
                    annotation_file_path = os.path.join(annotation_folder,annotation_file)

                        
                    ###Saves annotations appended to the list of annotations_results
                    with open(f'{annotation_file_path}', 'w') as f:
                        for ID,center_x,center_y,normalized_width,normalized_height in annotations_result:
                            f.write(f'{int(ID)} {center_x:.6f} {center_y:.6f} {normalized_width:.6f} {normalized_height:.6f} \n')

                    print(f'Processed image {current_image_basename}. {current_image_num+1} out of {len(all_image_files)} completed.')
                    current_image_num-=1
                else:
                    print('This is the first image. Cannot return to previous image')

            elif key==ord('z') or key==ord('Z'):
                if len(annotations_result)==0:
                    print("No annotations to undo.")
                    continue
                removed_annotation = annotations_result.pop()
                draw_existing_annotations()
                

            
                

            ###Exit
            elif key == 27:
                cv2.destroyAllWindows()
                return

            ###If the key is something else
            ###Make sure no bugs if something else is pressed
            elif key!=ord('c') and key!=ord('C') and key != ord('n') and key!=ord('N') and key != ord('p') and key!=ord('P') and key!=ord('z') and key!=ord('Z') and key!=27:
                continue
            


    print('All Images Processed')

    ###End process
    cv2.destroyAllWindows()

###Initiation 
###Checks if being run directly
if __name__ == "__main__":
    YOLO_Annotate()








