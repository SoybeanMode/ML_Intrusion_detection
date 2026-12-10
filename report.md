# ML_Intrusion_detection
Compare how different machine learning models can detect different cyberattacks from packet data.


## Abstract  

How effectively can different ML approaches identify malicious network activity? I tested this with a random forest, XGBoost, and CNN models to give a span of old to new model architectures and perspectives on this problem. I will use Sklearn for the XGBoost and RandomForest models as well as their training. For the CNN I will use Pytorch's NN.module to create a custom CNN where I will manually define the forward pass function and the model's architecture structure. The dataset I will be using describes network traffic using flow duration, packet counts and sizes, transfer rates, timing between packets, and protocol flags in both communication directions. Each flow is labeled as benign or as a specific attack type for model training and evaluation. My approach is to be as un-bias as possible for all the models. They are all initialized with almost exactly the same main arguments, excluding the model specific arguments, and receive the exact same training, validation, and testing data. On the CIC-IDS2017 binary classification task, Random Forest, XGBoost, and CNN achieved attack F1 scores of 99.73%, 99.84%, and 95.66%, respectively. XGBoost achieved the strongest performance, detecting 99.87% of attacks with a false positive rate of 0.0384%. These results show that the two tree-based models outperformed the CNN under the evaluated configuration. 

 

## Introduction 

Malicious network activity threatens the security and reliability of computer systems. Detecting this activity requires distinguishing attacks from normal legitimate traffic while minimizing false alarms/positives. Machine learning offers a way to identify patters across network traffic features, but its usefulness depends on both its ability to detect attacks and its tendency to incorrectly flag benign activity.  
This project compares three different approaches to network intrusion detection: Random Forest, XGBoost, and a custom convolutional neural network (CNN). The motivation is to evaluate how older and newer machine learning models compare to against one another in a structured and controlled environment. Furthermore, this is to evaluate if the CNN's learned feature representations provide an advantage over tree-based methods when applied to the same network flow data. The comparison considers attack detection performance alongside false positive rates, since missed attacks and unnecessary alerts represent different practical costs. A missed attack allows malicious traffic to pass without being identified, while a false positive marks legitimate communication as suspicious. Both errors matter when deciding whether a model is useful. A classifier that detects nearly every attack but produces frequent false alarms may create an excessive investigation workload. That being said, a model that rarely raises an alert may appear reliable while overlooking malicious activity. So for this reason, the goal is to compare how the models handle both classes rather than selecting a model based only on its overall percentage of correct predictions.  
The scope is binary classification using the CIC-IDS2017 dataset, which each network flow classified as benign or malicious. Input features describe flow duration, packet counts and sizes, transfer rates, packet timing, protocol flags, and other metadata of the packet traffic. All three models receive the same training, validation, and testing partitions to support a consistent comparison. Performance is evaluated using accuracy, precision, recall, attack F1, false positive rate, ROC-AUC, and average precision. The used dataset is roughly 83.13% benign data, so if a model always predicted benign, it would get an accuracy of 83.13%. This evaluation also measures performance on held-out network flows as well to get a true estimation on metrics from each model. 

 

## Background  

Network intrusion detection uses traffic characteristics to distinguish malicious activity from legitimate communication. This project treats detection as binary classification using flow features such as packet counts, transfer rates, duration, and protocol flags. Random Forest and XGBoost combine decision trees, while a CNN learns patterns through trainable convolutional filters. Attack F1, recall, and false positive rate help assess both attack detection and unnecessary alerts. 
The three models evaluated represent different approaches to learning from these features. Random Forest combines multiple decision trees for a prediction. XGBoost builds trees sequentially, each having their own target and purpose. The custom convolutional neural network uses trainable filters to learn patterns across the supplied feature arrangement.   
Disha and Waheed (2021) compared Decision Tree, Random Forest, Gradient Boosting Tree, and MLP models using UNSW-NB15. They also evaluated chi-square feature selection, reporting Decision Tree as their strongest classifier based on accuracy and false positive rate. ieeexplore.ieee.org This project instead uses CIC-IDS2017 and compares Random Forest, XGBoost, and a custom CNN on identical data partitions. Its contribution is a consistent evaluation of these models on held-out flows, emphasizing attack detection and false alarms. The project does not introduce a new intrusion detection algorithm. Instead, it implements a common preprocessing and evaluation procedure that makes the selected models easier to compare within one experiment. Using the same retained observations and partitions reduces differences caused by changes in the evaluation data. This allows the analysis to focus more directly on the behavior of the tested model configurations. The related study provides context for comparing classification approaches, but differences in datasets and experimental procedures mean that its reported scores cannot be used as a direct measure of this project's improvement.

Reference 

R. A. Disha and S. Waheed, “A Comparative study of machine learning models for Network Intrusion Detection System using UNSW-NB 15 dataset,” ICECIT, 2021. doi:10.1109/ICECIT54077.2021.9641471. 

CIC-IDS2017 — Canadian Institute for Cybersecurity, University of New Brunswick 

## Data 

This project uses the eight CIC-IDS2017 machine-learning CSV files provided by the Canadian Institute for Cybersecurity. The dataset contains benign traffic and attacks captured in a controlled network environment over five days. It is publicly available for research, with citation of the dataset paper requested by its creators. unb.ca Each observation represents a network flow, with features describing duration, packet counts and sizes, transfer rates, packet timing, and protocol flags. Original attack labels were combined into a binary target: benign or malicious. 
Preprocessing addressed inconsistent column names and removed rows containing missing or nonfinite feature values rather than imputing them. Data were divided into 60% training, 20% validation, and 20% testing partitions using seed 195, with identical partitions used across models. The test set contains 503,891 flows: 418,873 benign and 85,018 malicious. After preprocessing the dataset contained 1,511,631 training rows and 503,891 validation rows. The processed features and binary targets were saved separately as NumPy arrays. Metadata CSV files retained each observation's original attack category, source filename, and source row number. This separation allowed the models to train on numerical features while preserving information needed to investigate their predictions afterward. A metadata row corresponds to the same position in its associated feature and target arrays. The original attack category was therefore available for analysis without being included as an input feature, which would reveal the answer the model was supposed to predict.
Limitations can be the datasets-controlled environment, age, and unequal representation of attack categories. Removing invalid rows may also alter class representation. The testing set/held-out flows do not use unseen attack types but rather unseen network traffic and data. 
  

## Methodology 

An always-benign classifier served as the baseline, achieving 83.13% validation accuracy and illustrating why accuracy alone is insufficient for this imbalanced dataset. Random Forest, XGBoost, and a custom PyTorch CNN were compared to evaluate tree-based methods against convolutional feature learning.
Preprocessing standardized column names, removed rows with missing or nonfinite feature values, and converted labels into benign or malicious classes. Identical inputs with conflicting attack labels were quarantined, and repeated inputs were removed before splitting.Quarantining conflicting observations avoided assigning an arbitrary label when the same numerical input appeared under different original attack categories. Removing repeated inputs before splitting also prevented identical observations from appearing in both training and evaluation partitions. Without this step, a model could receive credit for recognizing a repeated input rather than distinguishing a new flow. These decisions changed the composition of the retained dataset, so the preprocessing report recorded removed observations by label. The report provides a record of how the experimental data differed from the original CSV files. A fixed seed of 195 produced approximately 60% training, 20% validation, and 20% testing partitions, stratified by original attack category. All models received the same partitions to support a consistent comparison.
Random Forest and XGBoost used unscaled numerical features. The CNN used standardized features to prevent differences in feature magnitude from dominating gradient-based optimization. The scaler was fitted only on training data, and those same scaling parameters were applied to validation and testing data. Features that were constant in training were also removed.
Random Forest used 100 trees, while XGBoost allowed up to 1,000 boosting rounds with a maximum depth of six and a learning rate of 0.05. The CNN used two convolutional layers followed by fully connected layers and was trained using Adam and binary cross-entropy loss. XGBoost and CNN used early stopping based on validation loss, with patience values of 50 rounds and 10 epochs, respectively. Early stopping limited training when additional updates no longer improved validation loss. For XGBoost, the maximum number of boosting rounds was an upper limit rather than a requirement to use every round. For the CNN, the checkpoint with the lowest validation loss was saved and restored before the final validation predictions were generated. This avoided evaluating only the final epoch when an earlier checkpoint performed better. Because validation loss influenced the selected training duration, the validation partition participated in model development and cannot be treated as a completely independent final test. Seeds and model hyperparameters were centralized in config.py.
Attack F1, recall, and false positive rate were emphasized to assess attack detection alongside unnecessary alerts. Accuracy, balanced accuracy, precision, ROC-AUC, and average precision provided additional comparisons. The reported results were calculated on the shared validation set; the test partition was not loaded by these training scripts.
Leakage safeguards included separating labels from input features, removing duplicate inputs before splitting, checking final feature hashes for overlap across partitions, and fitting the scaler only on training data. However, distinct flows associated with related network events may still occur across partitions. These experiments therefore evaluate within-dataset performance on held-out flows rather than generalization to unseen attack types or independent networks.  

## Results 
-- associated images located in the imgs folder --
All models were evaluated on the same 503,891 CIC-IDS2017 flows. The baseline comparison shows that each model substantially exceeded the always-benign baseline’s 83.13% accuracy. However, the baseline detected no attacks, demonstrating why attack recall, F1, and false positive rate are necessary alongside accuracy. In the comparison table, higher accuracy, balanced accuracy, precision, recall, and F1 indicate better performance, while a lower false positive rate is preferred. The confusion matrices provide the corresponding observation counts. Their diagonal cells contain correctly classified benign and malicious flows, while the off-diagonal cells contain false alarms and missed attacks. Reading these figures together helps distinguish a model's overall performance from the specific errors it makes. The baseline's zero false positive rate should not be interpreted as successful detection because it achieves that rate by never predicting an attack.
XGBoost achieved the strongest results, with an attack F1 of 99.84%, recall of 99.87%, and false positive rate of 0.0384%. Random Forest followed closely, achieving a 99.73% attack F1. The CNN achieved a lower but still strong attack F1 of 95.66%, with more missed attacks and false alarms. 
The confusion matrices show these differences directly. XGBoost missed 109 attacks and incorrectly flagged 161 benign flows, compared with 282 missed attacks and 178 false alarms for Random Forest. The CNN missed 3,929 attacks and generated 3,422 false alarms. These results favor the tree-based models under the tested configurations, with XGBoost providing the best combination of attack detection and low false alarm rates. 

 

## Discussion 

XGBoost performed best, achieving an attack F1 of 99.84%, compared with 99.73% for Random Forest and 95.66% for the CNN. It also produced the fewest missed attacks and false alarms. The CNN detected most attacks but generated substantially more errors, showing that greater model complexity did not improve performance under the tested configurations. The CNN's lower performance does not by itself explain which part of its design limited the result. Possible explanations include its convolutional structure, feature ordering, optimization settings, or training duration, but these remain hypotheses rather than established causes. The experiment did not vary these factors independently, so their individual effects cannot be separated. The objective conclusion is that this CNN configuration performed less effectively than the two tree-based configurations. Its result is still informative because it shows that adding a neural network to the comparison did not automatically improve attack detection.
These findings are limited to one dataset split and do not establish detection of unseen attack types, generalization to other networks, or real-time performance. Class imbalance and potentially related flows across partitions may also affect the results. Next steps include analyzing errors by attack category, checking for duplicates across splits, repeating experiments with different seeds, and evaluating previously unseen attack categories. 

 

## Conclusion 

This project compared Random Forest, XGBoost, and a custom CNN for binary intrusion detection using CIC-IDS2017. All three exceeded the always-benign baseline, while XGBoost achieved the strongest attack detection performance and lowest false positive rate. The tree-based models outperformed the CNN under the evaluated configurations, demonstrating that a more complex architecture does not necessarily produce better results. Evaluating attack recall, F1, and false positive rate alongside accuracy provided a clearer understanding of each model’s strengths and errors. However, these findings do not establish performance on unseen attack types or independent networks. Further evaluation would be needed to determine how well these models generalize beyond the current dataset and validation conditions.

## References 

I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” in Proc. ICISSP, 2018, pp. 108–116, doi: 10.5220/0006639801080116. 

Canadian Institute for Cybersecurity, “Intrusion detection evaluation dataset (CIC-IDS2017),” University of New Brunswick. Available: https://www.unb.ca/cic/datasets/ids-2017.html.  . 

R. A. Disha and S. Waheed, “A Comparative study of machine learning models for Network Intrusion Detection System using UNSW-NB 15 dataset,” in Proc. ICECIT, 2021, pp. 1–5, doi: 10.1109/ICECIT54077.2021.9641471. 

scikit-learn developers, “Getting Started,” scikit-learn documentation. Available: https://scikit-learn.org/stable/getting_started.html.  . scikit-learn 1.9.1 documentation 

XGBoost developers, “Get Started with XGBoost,” XGBoost documentation. Available: https://xgboost.readthedocs.io/en/stable/get_started.html.  . xgboost 3.4.2 documentation 

PyTorch contributors, “Learn the Basics,” PyTorch Tutorials. Available: https://docs.pytorch.org/tutorials/beginner/basics/intro.html.  . PyTorch Tutorials 2.14.0+cu130 documentation 

pandas developers, “Getting started tutorials,” pandas documentation. Available: https://pandas.pydata.org/pandas-docs/stable/getting_started/intro_tutorials/.  . pandas 3.1.2 documentation 

NumPy developers, “NumPy: the absolute basics for beginners,” NumPy documentation. Available: https://numpy.org/doc/stable/user/absolute_beginners.html.  . NumPy v2.5 Manual 

Matplotlib developers, “Pyplot tutorial,” Matplotlib documentation. Available: https://matplotlib.org/stable/tutorials/pyplot.html. 

Python Software Foundation, “json — JSON encoder and decoder,” Python documentation. Available: https://docs.python.org/3/library/json.html 

(Technically Dr. Del Vechhio because he gave me the idea to do this from a early lecture) 

## Contributions and AI Assistance. 

Tools used: Chat GPT, Copilot.  

Chat GPT was used to help create data preprocessing scripts and help record results from running the training scripts. Copilot was used exclusively for debugging purposes; it made no real substantive additions to any of the scripts. Chat GPT's contributions were verified by manually inspecting the output files that were produced from the preprocessing scripts. The files that contained the training, validation, and testing data were of type .npy which stores the data in binary. To manually inspect the data from here a JupyterNotebook was utilized and the Json import which allowed the data to be inerrable and therefore checked for its structure. Absolutely no Ai tools were used to create any machine learning code.
