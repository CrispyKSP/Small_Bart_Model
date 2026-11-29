import torch
import torch.nn as nn
from torch.nn import functional as F
import time
import os



'''
class BARTLanguageModel(nn.Module):
'''

def Embedder_Init(vocab_size_input,vocab_size_output):
	global Input_Embedder, Output_Embedder
	embedding_dim = 32

	Input_Embedder = nn.Embedding(vocab_size_input, embedding_dim)
	Output_Embedder = nn.Embedding(vocab_size_output, embedding_dim)

def Mapping_Chars(in_Char, out_Char):

	global in_ItoS, in_StoI
	global out_ItoS, out_StoI

	in_StoI = {}   # String to Int
	out_StoI = {}

	for Index, Character in enumerate(in_Char):
		in_StoI[Character] = Index
	for Index, Character in enumerate(out_Char):
		out_StoI[Character] = Index

	in_ItoS = {}  #Int to String
	out_ItoS = {}

	for Index, Character in enumerate(in_Char):
		in_ItoS[Index] = Character
	for Index, Character in enumerate(out_Char):
		out_ItoS[Index] = Character

def Encoder(type, String):

	Encoded_Lis = []

	print(String)

	if type == 1:

		for Character in String:

			Encoded_Lis.append(in_StoI[Character])

		return Encoded_Lis

	else:

		for Character in String:

			Encoded_Lis.append(out_StoI[Character])

		return Encoded_Lis


def Decoder(type, Index_Lis):

	Decoded_Lis = []

	if type == 1:

		for index in Index_Lis:

			Decoded_Lis.append(in_ItoS[index])

		return "".join(Decoded_Lis)

	else:
		for index in Index_Lis:

			Decoded_Lis.append(out_StoI[index])

		return "".join(Decoded_Lis)

def Embedding(type, tokens):

	return Input_Embedder(tokens) if type == 1 else Output_Embedder(tokens)

def File_Accessing(Path):

	with open(Path, "r", encoding="utf-8") as Data_file:

		Data_Set = Data_file.read()
		Chars = sorted(list(set(Data_Set)))

	return Chars, Data_Set

def main():

	start_time = time.perf_counter()

	global model
	global Chars_in_input, Input_Data_Set
	global Chars_in_output, Out_Data_Set
	global vocab_size_input, vocab_size_output


	in_Path = "Data/Input.txt"
	out_Path = "Data/Output.txt"
	Chars_in_input, Input_Data_Set = File_Accessing(in_Path)
	Chars_in_output, Output_Data_Set = File_Accessing(out_Path)
	vocab_size_input = len(Chars_in_input)
	vocab_size_output = len(Chars_in_output)
	print("Input ", vocab_size_input)
	#print(Chars_in_input)
	print("Output ", vocab_size_output)
	#print(Chars_in_output)

	Mapping_Chars(Chars_in_input, Chars_in_output)
	Embedder_Init(vocab_size_input,vocab_size_output)

	Input_Data_Token = torch.tensor(Encoder(1, Input_Data_Set[1:10]), dtype=torch.long)
	Embedded_Input_Token = Embedding(1, Input_Data_Token)

	Output_Data_Token = torch.tensor(Encoder(0, Output_Data_Set[1:10]), dtype=torch.long)
	Embedded_Output_Token = Embedding(0, Output_Data_Token)

	print("For Input")

	print(Input_Data_Set[1:10])
	print(Input_Data_Token)
	print(Embedded_Input_Token)

	print("For Output")

	print( Output_Data_Set[1:10])
	print(Output_Data_Token)
	print(Embedded_Output_Token)

	end_time = time.perf_counter()
	elapsed_time = end_time - start_time

	print(f"Execution time: {elapsed_time:.4f} seconds")

	'''
	Split_Data(Data_Token)
	Split = "train"
	model = BARTLanguageModel(nn.Module)
	optimizer = torch.optim.AdamW(model.parameter(), lr=1e-4)
	'''
main()