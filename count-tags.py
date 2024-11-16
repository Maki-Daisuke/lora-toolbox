import sys

dic = {}

for f in sys.argv[1:]:
    with open(f, 'r') as file:
        text = file.read()
        tags = text.split(', ')
        for tag in tags:
            if tag in dic:
                dic[tag] += 1
            else:
                dic[tag] = 1

sorted_dic = sorted(dic.items(), key=lambda x: x[1], reverse=True)
for tag, count in sorted_dic:
    print(f"{tag}: {count}")
