from PIL import Image
import struct

def img_tran(filename,dir):
    f = open(filename,'rb')
    index = 0
    buf = f.read()
    f.close()
    magic,images,rows,columns=struct.unpack_from('>IIII',buf,index)
    index += struct.calcsize('>IIII')

    for i in range(images):
        image = Image.new('L',(columns,rows))
        for x in range(rows):
            for y in range(columns):
                image.putpixel((y,x),int(struct.unpack_from('>B',buf,index)[0]))
                index += struct.calcsize('>B')
        print('save'+str(i)+'image')
        image.save(dir + str(i)+ '.png')


def label_tran(filename,saveFilename):
    f = open(filename, 'rb')
    index = 0
    buf = f.read()
    f.close()
    magic, labels = struct.unpack_from('>II', buf, index)
    index += struct.calcsize('>II')
    labelArr = [0] * labels
    for x in range(labels):
        labelArr[x] = int(struct.unpack_from('>B', buf, index)[0])
        index += struct.calcsize('>B')
        save = open(saveFilename, 'w')
        save.write(','.join(map(lambda x: str(x), labelArr)))
        save.write('\n')
        save.close()
        print('save labels success')

if __name__ == '__main__':
    img_tran('MNIST/train-images.idx3-ubyte','MNIST/train_image/train')
    img_tran('MNIST/t10k-images.idx3-ubyte','MNIST/test_image/test')
    label_tran('MNIST/train-labels.idx1-ubyte','MNIST/train_label/label1.txt')
    label_tran('MNIST/t10k-labels.idx1-ubyte', 'MNIST/test_label/label2.txt')