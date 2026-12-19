
"""
File operations using context managers

"""
if __name__ == '__main__':

    file_name='references1.txt'
    try:
        with open(file_name,'r',encoding='utf-8' ) as file:
            for line in file:
                if line.strip():  # check if line is not empty
                    print(line.strip())            
        print(f"{file} closed! ")
    except Exception as e:
        print(f"Exception in file operation:{e}")
    finally:
        print("file operation completed!")