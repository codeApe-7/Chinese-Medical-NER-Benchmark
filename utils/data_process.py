#coding:utf-8
import json
import os

#define the data transform class
class TransferData:
    '''
    transfer the sample format, Conform to model training
    '''
    def __init__(self):
        # Get the LSTM_CRF module directory as base path
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # 1. entity class, Chinese English dict load dict
        labels_file = os.path.join(base_path, "data", "labels.json")
        with open(labels_file, 'r', encoding='utf-8') as f:
            self.label_dict = json.load(f)

        # 2. entity tag_id dict
        tag2id_file = os.path.join(base_path, "data", "tag2id.json")
        with open(tag2id_file, 'r', encoding='utf-8') as f:
            self.tag2id_dict = json.load(f)

        # 3. origin data path
        self.origin_data_path = os.path.join(base_path, "data_origin")

        # 4. after transferring data save the result to the training data path
        self.train_filePath = os.path.join(base_path, "data", "train.text")

    def transfer(self):
        #1.get the origin data path and tagfile path
        #1.1 create and open the train.txt file
        with open(self.train_filePath, "w", encoding="utf-8") as fw:
            #1.2 Level-by-level loop through files
            for root, dirs, files in os.walk(self.origin_data_path):
                for file in files:
                    if "original" not in file:
                        continue
                    # concat the file path
                    file_path = os.path.join(root, file)
                    label_file_path = file_path.replace(".txtoriginal", "")
                    # eg:{4:'B-LOC',3:'I-LOC'}
                    res_dict = self.read_label_text(label_file_path)
                    #2.2 read the origin text,get not entity text，according to the entity tag write the token and tag
                    with open(file_path, "r", encoding="utf-8") as fr:
                        # 2.2.1 read the origin text
                        text = fr.read().strip()
                        # loop every char to get the tag
                        for index, char in enumerate(text):
                            char_label = res_dict.get(index, "O")
                            fw.write(char + "\t" + char_label + "\n")


    def read_label_text(self, label_file_path):
        '''
        read the label text
        :param label_file_path:
        :return:
        '''
        res_dict = {}
        with open(label_file_path, "r", encoding="utf-8") as fr:
            for line in fr.readlines():
                # split the line
                line_list = line.strip().split("\t")
                if len(line_list) < 4:
                    continue
                # line_list: ["疼痛","27","28","症状和体征"]
                # Get entity label name (e.g., "身体部位")
                label_name = line_list[3]
                # Get entity start index
                start_index = int(line_list[1])
                # Get entity end index
                end_index = int(line_list[2])
                # Get label tag (e.g., "BODY")
                label_tag = self.label_dict[label_name]

                # Tag all characters in the entity range
                for index in range(start_index, end_index + 1):
                    if index == start_index:
                        res_dict[index] = "B-" + label_tag
                    else:
                        res_dict[index] = "I-" + label_tag

            return res_dict


