/*
 * canonical_form_classification.h
 *
 *  Created on: Jan 27, 2024
 *      Author: betten
 */

#ifndef SRC_LIB_LAYER1_FOUNDATIONS_COMBINATORICS_CANONICAL_FORM_CLASSIFICATION_CANONICAL_FORM_CLASSIFICATION_H_
#define SRC_LIB_LAYER1_FOUNDATIONS_COMBINATORICS_CANONICAL_FORM_CLASSIFICATION_CANONICAL_FORM_CLASSIFICATION_H_



namespace orbiter {
namespace layer1_foundations {
namespace combinatorics {
namespace canonical_form_classification {




// #############################################################################
// any_combinatorial_object.cpp
// #############################################################################


//! wrapper for many different types of combinatorial objects that can all be represented by an incidence matrix (i.e. sets of sets).



class any_combinatorial_object {
public:
	geometry::projective_geometry::projective_space *P;


	int f_has_label;
	std::string label;
	// can be used for saving the graph during canonization


	object_with_canonical_form_type type;
		// t_PTS = a multiset of points
		// t_LNS = a set of lines
		// t_PNL = a set of points and a set of lines
		// t_PAC = a packing (i.e. q^2+q+1 sets of lines of size q^2+1)
		// t_INC = incidence geometry
		// t_LS = large set
		// t_MMX = multi matrix

	std::string input_fname;
	int input_idx;
	int f_has_known_ago;
	long int known_ago;

	std::string set_as_string;


		// used by t_PTS, t_LNS, t_INC:
		long int *set; // set[sz]
		int sz;

		// for t_PNL:
		long int *set2;
		int sz2;


		// for t_INC or t_LS
		int v;
		int b;
		int f_partition;
		int *partition; // [v + b], do not free !
		int f_inc_representation_of_graph;

		// for t_LS
		int design_k;
		int design_sz;

		// for t_PAC = packing, uses SoS
		miscellaneous::data_structures::set_of_sets *SoS;
		long int *original_data; // [SoS->nb_sets]
		// SoS is used by t_PAC

		int f_extended_incma; // add incidence matrix of lines vs planes

		// for t_MMX = multi matrix
		int m, n, max_val;


		miscellaneous::data_structures::tally *C;
	// used to determine multiplicities in the set of points


	any_combinatorial_object();
	~any_combinatorial_object();
	void set_label(
			std::string &object_label);
	void print_brief(
			std::ostream &ost);
	void print_rows(
			std::ostream &ost,
			canonical_form_classification::objects_report_options
				*Report_options,
			int verbose_level);
	void print_tex_detailed(
			std::ostream &ost,
			canonical_form_classification::objects_report_options
				*Report_options,
			int verbose_level);
	void print_incidence_matrices(
			std::ostream &ost,
			canonical_form_classification::objects_report_options
				*Report_options,
			int verbose_level);
	std::string stringify(
			int verbose_level);
	int can_dualize(
			int verbose_level);
	void dualize(
			any_combinatorial_object *&Any_combo,
			int verbose_level);
	void print_tex(
			std::ostream &ost, int verbose_level);
	void get_packing_as_set_system(
			long int *&Sets,
			int &nb_sets, int &set_size,
			int verbose_level);
	void init_input_fname(
			std::string &input_fname,
			int input_idx,
			int verbose_level);
	void init_point_set(
			long int *set, int sz,
		int verbose_level);
	void init_point_set_from_string(
			std::string &set_text,
			int verbose_level);
	void init_line_set(
			long int *set, int sz,
		int verbose_level);
	void init_line_set_from_string(
			std::string &set_text,
			int verbose_level);
	void init_points_and_lines(
		long int *set, int sz,
		long int *set2, int sz2,
		int verbose_level);
	void init_points_and_lines_from_string(
		std::string &set_text,
		std::string &set2_text,
		int verbose_level);
	void init_packing_from_set(
		long int *packing, int sz,
		int verbose_level);
	void init_packing_from_string(
			std::string &packing_text,
			int q,
			int verbose_level);
	void init_packing_from_set_of_sets(
			miscellaneous::data_structures::set_of_sets *SoS,
			int verbose_level);
	void init_packing_from_spread_table(
		long int *data,
		long int *Spread_table, int nb_spreads, int spread_size,
		int q,
		int verbose_level);
	void init_design_from_block_orbits(
			miscellaneous::data_structures::set_of_sets *Block_orbits,
			long int *Solution, int width,
			int k,
			int verbose_level);
	void init_design_from_block_table(
			long int *Block_table, int v, int nb_blocks, int k,
			int verbose_level);
	void init_incidence_geometry(
		long int *data, int data_sz, int v, int b, int nb_flags,
		int verbose_level);
	void init_incidence_geometry_from_vector(
		std::vector<int> &Flags, int v, int b, int nb_flags,
		int verbose_level);
	void init_incidence_geometry_from_string(
		std::string &data,
		int v, int b, int nb_flags,
		int verbose_level);
	void init_incidence_geometry_from_string_of_row_ranks(
		std::string &data,
		int v, int b, int r,
		int verbose_level);
	void init_large_set(
		long int *data, int data_sz,
		int v, int b, int k, int design_sz,
		int verbose_level);
	void init_large_set_from_string(
		std::string &data_text, int v, int k, int design_sz,
		int verbose_level);
	void init_graph_by_adjacency_matrix_text(
			std::string &adjacency_matrix_text, int N,
			int verbose_level);
	void init_graph_by_adjacency_matrix(
			long int *adjacency_matrix, int adj_sz, int N,
			int verbose_level);
	void init_graph_by_object(
			combinatorics::graph_theory::colored_graph *CG,
			int verbose_level);
	void init_incidence_structure_from_design_object(
			combinatorics::design_theory::design_object *Design_object,
			int verbose_level);
	void init_multi_matrix(
			std::string &data1,
			std::string &data2,
		int verbose_level);
	void init_multi_matrix_from_data(
			int nb_V, int nb_B, int *V, int *B, int *scheme,
			int verbose_level);
	void encoding_size(
			int &nb_rows, int &nb_cols,
			int verbose_level);
	void encoding_size_point_set(
			int &nb_rows, int &nb_cols,
			int verbose_level);
	void encoding_size_line_set(
			int &nb_rows, int &nb_cols,
			int verbose_level);
	void encoding_size_points_and_lines(
			int &nb_rows, int &nb_cols,
			int verbose_level);
	void encoding_size_packing(
			int &nb_rows, int &nb_cols,
			int verbose_level);
	void encoding_size_large_set(
			int &nb_rows, int &nb_cols,
			int verbose_level);
	void encoding_size_incidence_geometry(
			int &nb_rows, int &nb_cols,
			int verbose_level);
	void encoding_size_multi_matrix(
			int &nb_rows, int &nb_cols,
			int verbose_level);
	void canonical_form_given_canonical_labeling(
			int *canonical_labeling,
			miscellaneous::data_structures::bitvector *&B,
			int verbose_level);
	void encode_incma(
			encoded_combinatorial_object *&Enc,
			int verbose_level);
	void encode_point_set(
			encoded_combinatorial_object *&Enc,
			int verbose_level);
	void encode_line_set(
			encoded_combinatorial_object *&Enc,
			int verbose_level);
	void encode_points_and_lines(
			encoded_combinatorial_object *&Enc,
			int verbose_level);
	void encode_packing(
			encoded_combinatorial_object *&Enc,
			int verbose_level);
	void encode_large_set(
			encoded_combinatorial_object *&Enc,
			int verbose_level);
	void encode_incidence_geometry(
			encoded_combinatorial_object *&Enc,
			int verbose_level);
	void encode_multi_matrix(
			encoded_combinatorial_object *&Enc,
			int verbose_level);
	void collinearity_graph(
			int *&Adj, int &N,
			int verbose_level);
	void print();

};




// #############################################################################
// classification_of_objects_description.cpp
// #############################################################################




//! description of a classification of objects using class classification_of_objects



class classification_of_objects_description {

public:


	// TABLES/classification_of_objects.tex


	int f_save_classification;
	std::string save_prefix;

	int f_max_TDO_depth;
	int max_TDO_depth;

	int f_save_canonical_labeling;

	int f_save_ago;

	int f_save_transversal;

	int f_filter_ago_at_least;
	long int filter_ago_at_least_value;

	// nauty related stuff:

	int f_nauty_control;
	miscellaneous::l1_interfaces::nauty_interface_control *Nauty_control;




	classification_of_objects_description();
	~classification_of_objects_description();
	int read_arguments(
		int argc, std::string *argv,
		int verbose_level);
	void print();

};



// #############################################################################
// classification_of_objects.cpp
// #############################################################################




//! classification of combinatorial objects using a graph-theoretic approach; uses the slow class classify_bitvectors; used in combinatorial_object_stream, objects_after_classification


class classification_of_objects {

public:

	classification_of_objects_description *Descr;

	int f_projective_space;
	geometry::projective_geometry::projective_space *P;

	// input:

	combinatorics::canonical_form_classification::data_input_stream *IS;


	// output:

	combinatorics::canonical_form_classification::data_input_stream_output *Output;

#if 0
	classify_bitvectors *CB;

	long int *Ago; // [IS->nb_objects_to_test]
	int *F_reject; // [IS->nb_objects_to_test]


	// the classification:

	int nb_orbits; // number of isomorphism types

	int *Idx_transversal; // [nb_orbits]

	long int *Ago_transversal; // [nb_orbits]

	any_combinatorial_object **OWCF_transversal; // [nb_orbits]

	miscellaneous::l1_interfaces::nauty_output **NO_transversal; // [nb_orbits]


	miscellaneous::data_structures::tally *T_Ago;

#endif


	classification_of_objects();
	~classification_of_objects();
	void perform_classification(
			classification_of_objects_description *Descr,
			int f_projective_space,
			geometry::projective_geometry::projective_space *P,
			combinatorics::canonical_form_classification::data_input_stream *IS,
			int verbose_level);
	void classify_objects_using_nauty(
		int verbose_level);
	void process_any_object(
			combinatorics::canonical_form_classification::any_combinatorial_object *OwCF,
			int input_idx, long int &ago, int &f_reject,
			miscellaneous::l1_interfaces::nauty_output *&NO,
			combinatorics::canonical_form_classification::encoded_combinatorial_object *&Enc,
			int verbose_level);
	int process_object(
			combinatorics::canonical_form_classification::any_combinatorial_object *OwCF,
		long int &ago,
		int &iso_idx_if_found,
		miscellaneous::l1_interfaces::nauty_output *&NO,
		combinatorics::canonical_form_classification::encoded_combinatorial_object *&Enc,
		int verbose_level);
	// returns f_found, which is true if the object is already in the list
	std::string get_label();
	std::string get_label_tex();


};





// #############################################################################
// objects_report_options.cpp
// #############################################################################




//! options for the report for objects after classification



class objects_report_options {

public:

	// TABLES/objects_report_options.csv

	int f_export_flag_orbits;

	int f_show_incidence_matrices;

	int f_show_TDO;

	int f_show_TDA;

	int f_export_labels;

	int f_export_group_orbiter;
	int f_export_group_GAP;
	int f_export_group_magma;

	int f_lex_least;
	std::string lex_least_geometry_builder;

	int f_incidence_draw_options;
	std::string incidence_draw_options_label;

	int f_canonical_forms;

	int f_GDD;
	int GDD_order;

	objects_report_options();
	~objects_report_options();
	int read_arguments(
		int argc, std::string *argv,
		int verbose_level);
	void print();

};



// #############################################################################
// classify_bitvectors.cpp
// #############################################################################

//! classification of 0/1 matrices using canonical forms; slow because it does not use a hash table; used in classification_of_objects / data_input_stream_output, classification_of_varieties_nauty


// used by classification_of_varieties_nauty


class classify_bitvectors {
public:


	int nb_types;
		// the number of isomorphism types

	int rep_len;
		// the number of char we need to store the canonical form of
		// one object


	//Type_data
	//Type_extra_data
	//Type_rep
	//Type_mult
	// are all indexed in the order of isomorphism types
	// which is determined by the lexicograhic position of the canonical form


	uchar **Type_data;   // [nb_types]


		// Type_data[nb_types][rep_len]
		// the canonical form of the i-th representative is
		// Type_data[i][rep_len]
		// The array Type_data is sorted.

	int *Type_rep;  // [nb_types]

		// Type_rep[nb_types]
		// Type_rep[i] is the index of the candidate which
		// has been chosen as representative
		// for the i-th isomorphism type
		// This corresponds to input_index in classify_using_canonical_forms

	int *Type_mult;  // [nb_types]

		// Type_mult[nb_types]
		// Type_mult[i] gives the number of candidates which
		// are isomorphic to the i-th isomorphism class representative

	void **Type_extra_data;  // [nb_types]

		// Type_extra_data[nb_types]
		// Type_extra_data[i] is a pointer that is stored with the
		// i-th isomorphism class representative

	int N;
		// number of candidates (or objects) that we will test
	int n;
		// number of candidates that we have already tested

	int *type_of;
		// type_of[N]
		// type_of[i] is the isomorphism type of the i-th candidate


	// C_type_of, perm, perm_inv are computed in finalize()
	// after the classification

	miscellaneous::data_structures::tally *C_type_of;

		// the classification of type_of[N]
		// this will be computed in finalize()

	int *perm; // [nb_types]
	int *perm_inv; // [nb_types]

		// perm[] can be used to access the isomorphism
		// types of objects in the order in which they appear in the input stream

		// perm[] is the permutation that sorts Type_rep[]

	classify_bitvectors();
	~classify_bitvectors();
	void init(
			int N, int rep_len, int verbose_level);
	int search(
			uchar *data, int &idx, int verbose_level);
	void canonical_form_search_and_add_if_new(
			miscellaneous::data_structures::bitvector *Canonical_form,
			void *extra_data, int &f_found, int &idx_of_canonical_form,
			int verbose_level);
	// if f_found is true: idx_of_canonical_form is where the canonical form was found.
	// if f_found is false: idx_of_canonical_form is where the new canonical form was added.
	void search_and_add_if_new(
			uchar *data,
			void *extra_data, int &f_found, int &idx,
			int verbose_level);
	// if f_found is true: idx is where the canonical form was found.
	// if f_found is false: idx is where the new canonical form was added.
	int compare_at(
			uchar *data, int idx);
	void add_at_idx(
			uchar *data,
			void *extra_data, int idx, int verbose_level);
	void finalize(
			int verbose_level);
	// Computes C_type_of, perm and perm_inv
	void print_reps();
	void print_canonical_forms();
	void save(
			std::string &prefix,
		void (*encode_function)(void *extra_data,
			long int *&encoding, int &encoding_sz, void *global_data),
		void (*get_group_order_or_NULL)(void *extra_data,
				algebra::ring_theory::longinteger_object &go, void *global_data),
		void *global_data,
		int verbose_level);

};




// #############################################################################
// classify_using_canonical_forms.cpp
// #############################################################################

//! classification of objects using canonical forms and a hash table, used by iso_type

class classify_using_canonical_forms {
public:


	int nb_input_objects;


	// the orbit transversal:


	std::vector<miscellaneous::data_structures::bitvector *> Bitvector_array;

		// The canonical forms of the isomorphism types
		// in the order that they are encountered.
		// The canonical form is encoded as a bitvector,
		// so two canonical forms can be compared and
		// we can compute a hash value of a canonical form


	std::vector<void *> Objects;

	// The objects representing distinct isomorphism classes
	// in the order that they are encountered.
	// The objects are of type any_combinatorial_object

	std::vector<long int> Ago;
	// The ago in the order that they are encountered

	std::vector<int> input_index;
	// The index in the input of the first time
	// that the isomorphism type was encountered


	std::multimap<uint32_t, int> Hashing;
		// We store the pair (hash, idx)
		// where hash is the hash value of the set and idx is the
		// index in the table Bitvector_array where the object is stored.
		//
		// We use a multimap because the hash values are not unique.
		// two objects may have the same hash value.
		// Map cannot handle that.


	//std::vector<void *> Input_objects;
	//std::vector<int> orbit_rep_of_input_object;

	classify_using_canonical_forms();
	~classify_using_canonical_forms();
	void orderly_test(
			any_combinatorial_object *OwCF,
			miscellaneous::l1_interfaces::nauty_interface_control *Nauty_control,
			int &f_accept, int verbose_level);
	void save_to_csv(
			std::string &fname_base,
			int f_identify_duals_if_possible,
			miscellaneous::l1_interfaces::nauty_interface_control *Nauty_control,
			int verbose_level);
	void make_table_of_strings(
			std::string *&Col_headings,
			std::string *&Table, int &nb_rows, int &nb_cols,
			int f_identify_duals_if_possible,
			miscellaneous::l1_interfaces::nauty_interface_control *Nauty_control,
			int verbose_level);
	// assumes that the Objects are of type any_combinatorial_object
	void find_object(
			any_combinatorial_object *OwCF,
			miscellaneous::l1_interfaces::nauty_interface_control *Nauty_control,
			int &f_found, int &idx,
			miscellaneous::l1_interfaces::nauty_output *&NO,
			miscellaneous::data_structures::bitvector *&Canonical_form,
			int verbose_level);
		// if f_found is true, Bitvector_array[idx] agrees with the given object
	void add_object(
			any_combinatorial_object *OwCF,
			miscellaneous::l1_interfaces::nauty_interface_control *Nauty_control,
			int &f_new_object,
			int verbose_level);
	int identify_object(
			any_combinatorial_object *Any_combo,
			miscellaneous::l1_interfaces::nauty_interface_control *Nauty_control,
			int &object_idx, uint32_t &hash, int verbose_level);
	// Does not destroy Any_combo

};



// #############################################################################
// data_input_stream_description_element.cpp:
// #############################################################################


//! describes one element in an input stream of combinatorial objects


class data_input_stream_description_element {
public:
	enum data_input_stream_type input_type;
	std::string input_string;
	std::string input_string2;
	std::string input_string3;

	// for t_data_input_stream_file_of_designs:
	int input_data1; // N_points
	int input_data2; // b = number of blocks
	int input_data3; // k = block size
	int input_data4; // partition class size


	data_input_stream_description_element();
	~data_input_stream_description_element();
	void print();
	void init_set_of_points(
			std::string &a);
	void init_set_of_lines(
			std::string &a);
	void init_set_of_points_and_lines(
			std::string &a, std::string &b);
	void init_packing(
			std::string &a, int q);
	void init_file_of_points(
			std::string &a);
	void init_file_of_points_csv(
			std::string &fname, std::string &col_header);
	void init_file_of_lines(
			std::string &a);
	void init_file_of_packings(
			std::string &a);
	void init_file_of_packings_through_spread_table(
			std::string &a,
			std::string &fname_spread_table,
			std::string &col_label,
			int q);
	void init_file_of_designs_through_block_orbits(
			std::string &a, std::string &b, int v, int k);
	void init_file_of_designs_through_blocks(
			std::string &fname_blocks,
			std::string &col_label, int v, int b, int k);
	void init_file_of_point_set(
			std::string &a);
	void init_file_of_designs(
			std::string &fname, std::string &col_header,
				int N_points, int b, int k,
				int partition_class_size);
	void init_file_of_incidence_geometries(
			std::string &a,
				int v, int b, int f);
	void init_file_of_incidence_geometries_csv(
			std::string &file, std::string &column,
				int v, int b, int f);
	void init_file_of_incidence_geometries_by_row_ranks(
			std::string &a,
				int v, int b, int r);
	void init_incidence_geometry(
			std::string &a,
				int v, int b, int f);
	void init_incidence_geometry_by_row_ranks(
			std::string &a,
				int v, int b, int r);
	void init_from_parallel_search(
			std::string &fname_mask,
			int nb_cases, std::string &cases_fname);
	void init_orbiter_file(
			std::string &fname);
	void init_csv_file(
			std::string &fname, std::string &column_heading);
	void init_graph_by_adjacency_matrix(
			std::string &adjacency_matrix,
				int N);
	void init_graph_object(
			std::string &object_label);
	void init_design_object(
			std::string &object_label);
	void init_graph_by_adjacency_matrix_from_file(
			std::string &fname,
			std::string &col_label,
				int N);
	void init_multi_matrix(
			std::string &a, std::string &b);
	// a= m, n, max_value
	// b= m values for the rows,
	// n values for the columns,
	// and then the m * n entries of the matrix
	void init_geometric_object(
			std::string &label);
	void init_Kaempfer_file(
			std::string &label);

};


// #############################################################################
// data_input_stream_description.cpp:
// #############################################################################


//! description of input data for classification of geometric objects from the command line


class data_input_stream_description {
public:

	// TABLES/data_input_stream.tex

	int f_label;
	std::string label_txt;
	std::string label_tex;

	int nb_inputs;

	std::vector<data_input_stream_description_element> Input;

	data_input_stream_description();
	~data_input_stream_description();
	int read_arguments(
			int argc, std::string *argv,
		int verbose_level);
	void print();
	void print_item(
			int i);


};



// #############################################################################
// data_input_stream_output.cpp:
// #############################################################################


//! input data for classification of geometric objects from the command line


class data_input_stream_output {
public:


	classification_of_objects *Classification_of_objects;


	// output from the canonical form algorithm:

	classify_bitvectors *CB;

	int nb_input; // = Classification_of_objects->IS->Objects.size();


	// each of the following is indexed by the input_idx,
	// not by the index in the isomorphism transversal
	// all are allocated in init()

	long int *Ago; // [nb_input]
	int *F_reject; // [nb_input]
	miscellaneous::l1_interfaces::nauty_output **NO; // [nb_input]
	any_combinatorial_object **OWCF; // [nb_input]
		// = IS->Objects[input_idx]




	// the classification:

	int nb_orbits; // number of isomorphism types

	// allocated in after_classification()

	int *Idx_transversal; // [nb_orbits]
		// Idx_transversal[i] is the input index of the i-th isomorphism class

	long int *Ago_transversal; // [nb_orbits]
		// Ago_transversal[i] is the order of the
		// automorphism group of the i-th isomorphism class


	//any_combinatorial_object **OWCF_transversal; // [nb_orbits]



	miscellaneous::data_structures::tally *T_Ago;
	// stats of Ago_transversal, computed in after_classification()


	data_input_stream_output();
	~data_input_stream_output();
	void init(
			classification_of_objects *Classification_of_objects,
			int verbose_level);
	void after_classification(
			int verbose_level);
	void save_automorphism_group_order(
			int verbose_level);
	void save_transversal(
			int verbose_level);
	void report_summary_of_iso_types(
			std::ostream &ost, int verbose_level);
	void create_summary_of_iso_types_table(
			std::string *&Table,
			int &nb_rows, int &nb_cols,
			int verbose_level);



};



// #############################################################################
// data_input_stream.cpp:
// #############################################################################


//! input data for classification of geometric objects from the command line


class data_input_stream {
public:

	data_input_stream_description *Descr;

	int nb_objects_to_test;

	std::vector<void *> Objects; // void pointer has type any_combinatorial_object *Any_combo

	data_input_stream();
	~data_input_stream();
	void init(
			data_input_stream_description *Descr, int verbose_level);
	int count_number_of_objects_to_test(
		int verbose_level);
	void read_objects(
			int verbose_level);
	// the objects will be stored in Objects,
	// which is an array of pointers to any_combinatorial_object
	void filter_objects(
			long int *Index_of_objects, int nb_objects,
			int verbose_level);


};


// #############################################################################
// encoded_combinatorial_object.cpp
// #############################################################################

//! encoding of combinatorial object for use with nauty


class encoded_combinatorial_object {

private:
	int *Incma; // [nb_rows * nb_cols]

public:
	int nb_rows0;
	int nb_cols0;

	int nb_flags;
	int nb_rows;
	int nb_cols;
	int *partition; // [canonical_labeling_len]

	int canonical_labeling_len; // = nb_rows + nb_cols

	// the permutation representation
	// will be on invariant set:
	int invariant_set_start;
	int invariant_set_size;

	encoded_combinatorial_object();
	~encoded_combinatorial_object();
	void init_everything(
			int nb_rows, int nb_cols,
			int *Incma, int *partition,
			int verbose_level);
	void init_with_matrix(
			int nb_rows, int nb_cols, int *incma,
			int verbose_level);
	void init_row_and_col_partition(
			int *V, int nb_V, int *B, int nb_B,
			int verbose_level);
	void init(
			int nb_rows, int nb_cols,
			int verbose_level);
	std::string stringify_incma();
	int get_nb_flags();
	int *get_Incma();
	void set_incidence_ij(
			int i, int j);
	int get_incidence_ij(
			int i, int j);
	void set_incidence(
			int a);
	void create_Levi_graph(
			combinatorics::graph_theory::colored_graph *&CG,
			std::string &label,
			int verbose_level);
	void init_canonical_form(
			encoded_combinatorial_object *Enc,
			miscellaneous::l1_interfaces::nauty_output *NO,
			int verbose_level);
	void print_incma();
	void save_incma(
			std::string &fname_base, int verbose_level);
	void print_partition();
	void compute_canonical_incma(
			int *canonical_labeling,
			int *&Incma_out, int verbose_level);
	void compute_canonical_form(
			miscellaneous::data_structures::bitvector *&Canonical_form,
			int *canonical_labeling, int verbose_level);
	void incidence_matrix_projective_space_top_left(
			geometry::projective_geometry::projective_space *P,
			int verbose_level);
	void extended_incidence_matrix_projective_space_top_left(
			geometry::projective_geometry::projective_space *P,
			int verbose_level);
	void canonical_form_given_canonical_labeling(
			int *canonical_labeling,
			miscellaneous::data_structures::bitvector *&B,
			int verbose_level);
	void latex_set_system_by_rows_and_columns(
			std::ostream &ost,
			int verbose_level);
	void latex_set_system_by_columns(
			std::ostream &ost,
			int verbose_level);
	void latex_set_system_by_rows(
			std::ostream &ost,
			int verbose_level);
	void latex_incma_as_01_matrix(
			std::ostream &ost,
			int verbose_level);
	void latex_incma(
			std::ostream &ost,
			miscellaneous::graphics::draw_incidence_structure_description
				*Draw_incidence_structure_description,
			int verbose_level);
	void latex_TDA_incidence_matrix(
			std::ostream &ost,
			miscellaneous::graphics::draw_incidence_structure_description
				*Draw_incidence_structure_description,
			int nb_orbits, int *orbit_first, int *orbit_len, int *orbit,
			int verbose_level);
	void compute_labels(
			int nb_orbits, int *orbit_first, int *orbit_len, int *orbit,
			int *&point_labels, int *&block_labels,
			int verbose_level);
	void latex_TDA_with_labels(
			std::ostream &ost,
			miscellaneous::graphics::draw_incidence_structure_description *Draw_options,
			int nb_orbits, int *orbit_first, int *orbit_len, int *orbit,
			int verbose_level);
	void latex_canonical_form(
			std::ostream &ost,
			miscellaneous::graphics::draw_incidence_structure_description *Draw_options,
			miscellaneous::l1_interfaces::nauty_output *NO,
			int verbose_level);
	void apply_canonical_labeling(
			int *&Inc2,
			miscellaneous::l1_interfaces::nauty_output *NO);
	void apply_canonical_labeling_and_get_flags(
			int *&Inc2,
			int *&Flags, int &nb_flags_counted,
			miscellaneous::l1_interfaces::nauty_output *NO);
	void latex_canonical_form_with_labels(
			std::ostream &ost,
			miscellaneous::graphics::draw_incidence_structure_description *Draw_options,
			miscellaneous::l1_interfaces::nauty_output *NO,
			std::string *row_labels,
			std::string *col_labels,
			int verbose_level);

};






}}}}



#endif /* SRC_LIB_LAYER1_FOUNDATIONS_COMBINATORICS_CANONICAL_FORM_CLASSIFICATION_CANONICAL_FORM_CLASSIFICATION_H_ */
