/**
 * @file    linalg.h
 * @brief   vector and matrix class and class methods.
 * @author  Kaushik kalita, Reseatch Scholar, CPP-IPR
 * @date    2024-05-24 
 *
 * Part of SLAP - Simple Linear Algebra Programme.
 * See LICENSE for terms of use.
 */
#pragma once

#include <iostream>
#include <stdexcept>
#include <cstring>
#include <cmath>
#include <iomanip> 
#include <iterator>
//#include <thread>
#include <vector>
#include <omp.h>
//#include "function.h"
//#include "solvers.h"
//#include "sparse.h"
//


namespace slap  
{


template <typename T>
class vec;

template <typename T>
struct SparseMatrix;


/**
 * @class Matrix
 * @brief Class for representing a 2D matrix and performing various matrix operations through operator overloading.
 * @tparam T The type of elements stored in the matrix (e.g., double, float, int).
 */
template <typename T>
class Matrix
{
public:

    /**
     * @brief Constructor for the Matrix template class.
     * @param row number of rows.
     * @param  col number of column.
     */
    Matrix(int row, int col);
    /**
     * @brief Default constructor for Matrix.
     */
    Matrix();
    /**
     * @brief Copy constructor for Matrix class.
     * @param other The matrix to copy from.
     */
    Matrix(const Matrix<T> &other);
    /**
     * @brief Assignment operator for Matrix.
     * @param other The matrix to assign from.
     * @return Reference to the assigned matrix.
     */
    Matrix& operator=(const Matrix<T> &other);

    Matrix& operator=(const T& value);
    /**
     * @brief Addition operator for Matrix.
     * @param other The matrix to add.
     * @return A new matrix which is the sum of the current matrix and the other matrix.
     */
    Matrix<T> operator+(const Matrix<T> &other) const;
    /**
     * @brief Subtraction operator for Matrix.
     * @param other The matrix to subtract.
     * @return A new matrix which is the difference between the current matrix and the other matrix.
     */
    Matrix<T> operator-(const Matrix<T> &other)const;
    /**
     * @brief Multiplication operator for Matrix.
     * @param other The matrix to multiply.
     * @return A new matrix which is the product of the current matrix and the other matrix.
     */
    Matrix<T> operator*(const Matrix<T> &other)const;
    /**
     * @brief Multiplication operator for Matrix and vector.
     * @param v The vector to multiply.
     * @return A new vector which is the product of the current matrix and the vector.
     */

    Matrix<T>& operator/=(double scalar);
    Matrix<T> operator/(double scalar) const;

    vec<T> operator*(const vec<T> &v)const;
    /**
     * @brief Method to input elements into the matrix.
     */
    void input();
    /**
     * @brief Overloaded function call operator to access matrix elements.
     * @param n Row index.
     * @param m Column index.
     * @return Reference to the element at (n, m).
     */
    T& operator()(int n, int m);
    const T& operator()(int n, int m) const;
    void display() const;

    // 'const' is required here because string literals like "something" in v.display("something")create a
    // temporary std::string (an rvalue). C++ forbids binding a non-const
    // lvalue reference which is std::string&  to a temporary object, whereas
    // 'const std::string&' promises read-only access and avoids copying.
    void display(const std::string &name) const;

    Matrix(Matrix&& other) noexcept;
    Matrix& operator=(Matrix&& other) noexcept;

    /**
     * @brief Destructor for Matrix.
     */
    ~Matrix();

    //-------friend function ----------------------------
    template <typename U> // Changed from T to U
    friend Matrix<U> slice(const Matrix<U> &M, int row_start, int row_end, int col_start, int col_end);
    
    template <typename U> // Changed from T to U
    friend Matrix<U> diagonalPreconditioner(const Matrix<U> &M);
    
    template <typename U> // Changed from T to U
    friend Matrix<U> transpose(const Matrix<U> &A);
    
    template <typename U> // Changed from T to U
    friend vec<U> cg(const Matrix<U> &A, vec<U> &x, const vec<U> &b, int max_iteration, double tolerance);

    template<typename U>
    friend vec<U> cg_sparse(const SparseMatrix<U> &A, vec<U> &x, const vec<U> &b, int max_iteration, double tolerance);
    
    template <typename U> // Changed from T to U
    friend vec<U> pcg(const Matrix<U> &A, vec<U> &x, const vec<U> &b, int max_iteration, double tolerance);

    template <typename U>
    friend SparseMatrix<U> DenseToSparse(const Matrix<U> &M);

    template<typename U>
    friend vec<U> gausselimination(Matrix<U> &A,vec<U> &b);
    
    template <typename U> // Changed from T to U
    friend bool symmetrycheck(const Matrix<U> &A);
    
    template <typename U> // Changed from T to U
    friend vec<U> flatten(const Matrix<U> &M);

    template <typename U>
    friend bool IsUppperTriangular(const Matrix<U> &A);

private:
    /// number of rows
    int row;
    /// number of column
    int col;
    //contiguous memory (1D buffer)
    T *data;
};


/**
 * @class vec
 * @brief Class for representing a vector and performing various vector operations.
 * @tparam T The type of elements stored in the vector (e.g., double, float, int).
 */
template <typename T>
class vec
{
public:
    vec(int size);
    vec();
    //vec() : arr1(nullptr), size(0) {}
    vec(const vec<T> &other);
    vec& operator=(const vec<T> &other);
    //Assignment operator to set all elements to a single value
    vec& operator=(const T& value); 
    vec<T> operator+(const vec<T> &other) const;
    vec<T> operator-(const vec<T> &other) const;
    T operator*(const vec<T> &other) const;
    vec<T> &operator/=(double scalar);
    vec<T> &operator += (const vec<T> &other);
    vec<T> operator/(double scalar) const;
    // Trailing 'const' promises this method won't modify the vector.
    // Even though it returns a new vector, the compiler only checks the signature-
    // without 'const', calling (v * 2.0) on a 'const vec' will fail to compile.
    vec<T> operator*(double scalar) const;
    void display() const;
    void display(const std::string &name) const;
    void set(double value);
    inline T& operator()(int n);
    // Two 'const's explaination:
    // 1. Leading 'const T&': caller can only read the returned element (prevents v(0) = 5).
    // 2. Trailing 'const': promises this method won't modify the vector, allowing v(0) on a 'const vec'.
    inline const T& operator()(int n) const;
    double norm() const;
    int getSize() const;
    void clear();
    //void Scatter(double lc , double spwt);
    ~vec();
    

    vec(vec&& other) noexcept;
    vec& operator=(vec&& other) noexcept;

    //-------friend function ----------------------------
    template <typename U> // Changed from T to U
    friend vec<U> slice(const vec<U> &v, int start, int end);
    
    template <typename U> // Changed from T to U
    friend class Matrix;
    
    template <typename U> // Changed from T to U
    friend vec<U> cg(const Matrix<U> &A, vec<U> &x, const vec<U> &b, int max_iteration, double tolerance);

    template<typename U>
    friend vec<U> cg_sparse(const SparseMatrix<U> &A, vec<U> &x, const vec<U> &b, int max_iteration, double tolerance); 
    
    template <typename U> // Changed from T to U
    friend vec<U> pcg(const Matrix<U> &A, vec<U> &x, const vec<U> &b, int max_iteration, double tolerance);
    
    template <typename U> // Changed from T to U
    friend Matrix<U> unflatten(const vec<U> &v, int row, int col);
    
    template <typename U> // Changed from T to U
    friend Matrix<U> unflatten(const vec<U> &v);

    template<typename U>
    friend vec<U> gausselimination(Matrix<U> &A, vec<U> &b);

    template <typename U>
    friend vec<U> spMVmul(const SparseMatrix<U> &SM, const vec<U> &x);



    // Iterator support for range-based for loops
    // arr1 is pointer to first element of the vector by default
    // so we use T* (because using T means  T* to T conversion)
    T* begin() { return arr1; }
    T* end()   { return arr1 + size; }

    const T* begin() const { return arr1; }
    const T* end()   const { return arr1 + size; }

    private:
    int size;
    T *arr1;
};


//-----------------------------Declaration of Methods---------------------------------------
//
//the compiler needs to see template declaration and defination together, ifnot it throws linking error 
//so it is best advised to use single header or implrmnation file declaration when using template.
//will look into separte declartion in future, Now this library is header only
//

template <typename T>
Matrix<T>::Matrix(int row, int col) : row(row), col(col)
{
    data = new T[row * col]();
}


// Default constructor that takes no argument
template <typename T>
Matrix<T>::Matrix() : row(0), col(0), data(nullptr) {}


template <typename T>
Matrix<T>::Matrix(const Matrix<T> &other) : row(other.row), col(other.col)
{
    int total  = row * col;
    data = new T[total];
    std::copy(other.data, other.data + total, data);
}

template <typename T>
Matrix<T> &Matrix<T>::operator=(const Matrix<T> &other)
{
    if (this == &other)
    {
        return *this;
    }

    int total = other.row * other.col;

    if (row != other.row || col != other.col)
    {
        delete[] data;
        row  = other.row;
        col  = other.col;
        data = new T[total];
    }

    std::copy(other.data, other.data + total, data);

    return *this;
}


template <typename T>
Matrix<T>& Matrix<T>::operator=(const T& value)
{
    int total = row * col;
    std::fill(data, data + total, value);
    return *this;
}



template <typename T>
Matrix<T> Matrix<T>::operator+(const Matrix<T> &other)const
{
    if (row != other.row || col != other.col)
    {
        throw std::invalid_argument("Matrices must have the same dimensions for addition");
    }
    Matrix result(row, col);
    int total = row * col;

    #pragma omp parallel for schedule(static) if(total > 50000)
    for (int i = 0; i < total; ++i)
    {
        result.data[i] = data[i] + other.data[i];
    }
    return result;
}

template <typename T>
Matrix<T> Matrix<T>::operator-(const Matrix<T> &other)const
{
    if (row != other.row || col != other.col)
    {
        throw std::invalid_argument("Matrices must have the same dimensions for subtraction");
    }
    Matrix result(row, col);
    int total = row * col;

    #pragma omp parallel for schedule(static) if (total >50000)
    for (int i = 0; i < total; ++i)
    {
        
        result.data[i] = data[i] - other.data[i];
    }
    return result;
}

// MATRIX * MATRIX MULTIPLICATION (THREAD-SAFE)
template <typename T>
Matrix<T> Matrix<T>::operator*(const Matrix<T> &other)const
{
    if (col != other.row)
    {
        throw std::invalid_argument("Matrix multiplication is not possible");
    }
    
    Matrix result(row, other.col);
    
    #pragma omp parallel for schedule(static) if (row*col > 10000)
    for (int i = 0; i < row; ++i)
    {
        for (int k = 0; k < col; ++k)
        {
            T aik = data[i*col + k];
            for( int j = 0; j < other.col; j++)
            {
                result.data[i * other.col + j] += aik * other.data[k * other.col + j];
            }
        }
    }
    
    return result;
}


template <typename T>
Matrix<T>& Matrix<T>::operator/=(double scalar)
{
    if (std::abs(scalar) < 1e-15)
    {
        throw std::invalid_argument("Division by zero in Matrix::operator/=");
    }

    int total = row * col;
    #pragma omp parallel for schedule(static) if (total > 50000)
    for (int i = 0; i < total; ++i)
    {
        data[i] /= scalar;
    }

    return *this;
}

//doesnot change the operand
template <typename T>
Matrix<T> Matrix<T>::operator/(double scalar) const
{
    if (std::abs(scalar) < 1e-15)
    {
        throw std::invalid_argument("Division by zero in Matrix::operator/");
    }

    Matrix<T> result(row, col);

    int total = row * col;

    #pragma omp parallel for schedule(static) if(total > 50000)
    for (int i = 0; i < total; ++i)
    {
        
        result.data[i] = data[i] / scalar;
        
    }

    return result;
}


// MATRIX * VECTOR MULTIPLICATION (SAFE)
template <typename T>
vec<T> Matrix<T>::operator*(const vec<T> &v)const
{
    if (col != v.size)
    {
        throw std::invalid_argument("Matrix column count must match vector size for multiplication");
    }

    vec<T> result(row);

    // thread-local accumulation + unique writes per thread
    #pragma omp parallel for schedule(static) if(row * col > 10000)
    for (int i = 0; i < row; ++i)
    {
        T sum = 0;  //Thread-local: each thread gets own copy
        int row_offset = i*col;
        
        // Accumulate into local variable (no contention)
        for (int j = 0; j < col; ++j)
        {
            sum += data[row_offset + j] * v.arr1[j];
        }
        
        // Single safe write to unique location
        result.arr1[i] = sum;  //Each thread writes different row
    }

    return result;
}

template <typename T>
void Matrix<T>::input()
{
    int total = row * col;
    for (int i = 0; i < total; ++i)
    {
        std::cin >> data[i];
    }
}

template <typename T>
void Matrix<T>::display() const
{
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "-------------Matrix display----------------" << std::endl;
    for (int i = 0; i < row; i++)
    {
        for (int j = 0; j < col; j++)
        {
            std::cout << data[i * col + j] << "\t";
        }
        std::cout << std::endl;
    }
    std::cout << "-------------------------------------------" << std::endl;
}


template <typename T>
void Matrix<T>::display(const std::string &name) const
{
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "displaying matrix :"<<name<< std::endl;
    for (int i = 0; i < row; i++)
    {
        for (int j = 0; j < col; j++)
        {
            std::cout << data[i * col + j] << "\t";
        }
        std::cout << std::endl;
    }
    std::cout << "-------------------------------------------" << std::endl;
}


template <typename T>
Matrix<T>::~Matrix()
{
    delete[] data;
}

template <typename T>
inline T& Matrix<T>::operator()(int n, int m)
{
    //if (n < 0 || n >= row || m < 0 || m >= col)
    //{
    //   throw std::out_of_range("Matrix subscript out of bounds");
    //}
    return data[n * col + m];
}


template <typename T>
inline const T& Matrix<T>::operator()(int n, int m) const
{
    return data[n * col + m];
}

template <typename T>
Matrix<T>::Matrix(Matrix&& other) noexcept : row(other.row), col(other.col), data(other.data)
{
    other.data = nullptr;
    other.row = 0;
    other.col = 0;
}

template <typename T>
Matrix<T>& Matrix<T>::operator=(Matrix&& other) noexcept
{
    if (this != &other)
    {
        delete[] data;

        row = other.row;
        col = other.col;
        data = other.data;

        other.data = nullptr;
        other.row = 0;
        other.col = 0;
    }
    return *this;
}


// ------------------------ VECTOR CLASS ------------------------
/*
Declaration of methods of vector class
*/
template <typename T>
vec<T>::vec(int size) : size(size)
{
    arr1 = new T[size];
    for( int i =0 ; i < size ; i++)
    {
        //arr1[i] = 0;
        arr1[i] = T();
    }
}

//dafault constructor
template <typename T>
vec<T>::vec() : size(0),arr1(nullptr) {}


//copy constructor
template <typename T>
vec<T>::vec( const vec<T> &other) : size(other.size)
{
    arr1 = new T[size];
    std::copy(other.arr1, other.arr1 + size, arr1);
}

template <typename T>
vec<T>& vec<T>::operator=(const vec<T> &other)
{
    if (this == &other)
    {
        return *this;
    }

    if (size != other.size)
    {
        throw std::invalid_argument("Vector dimensions do not match");
    }

    std::copy(other.arr1, other.arr1 + size, arr1);
    return *this;
}

//********
template <typename T>
vec<T>& vec<T>::operator=(const T &value)
{
    for (int i = 0; i < size; ++i)
    {
        arr1[i] = value;
    }
    return *this;
}

//*********
//------------------------------VECTOR ADDITION STARTS----------------------------
//  Both the function do is addition
//  1st one create new vector without changing the operand
template <typename T>
vec<T> vec<T>::operator+( const vec<T> &other)const 
{
    if (size != other.size)
    {
        throw std::invalid_argument("Vectors must have the same dimensions for addition");
    }

    vec result(size);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < size; i++)
    {
        result.arr1[i] = arr1[i] + other.arr1[i];
    }
    return result;
}

//  this one changes the operand shoud be fast as it doesnot create new vector
template <typename T>
vec<T> &vec<T>::operator += (const vec<T> &other)
{
    #pragma omp parallel for schedule(static)
    for(int i = 0;i < size; i++)
    {
        arr1[i] += other.arr1[i];
    }
					
	return (*this);
}
////----------------------------------------------------------

template <typename T>
vec<T> vec<T>::operator-(const  vec<T> &other)const 
{
    if (size != other.size)
    {
        throw std::invalid_argument("Vectors must have the same dimensions for subtraction");
    }

    vec result(size);
    
    for (int i = 0; i < size; i++)
    {
        result.arr1[i] = arr1[i] - other.arr1[i];
    }
    return result;
}

template <typename T>
T vec<T>::operator*(const  vec<T> &other)const 
{
    if (size != other.size)
    {
        throw std::invalid_argument("Vectors must have the same dimensions for dot product");
    }

    T result = 0;
    for (int i = 0; i < size; i++)
    {
        result += arr1[i] * other.arr1[i];
    }
    return result;
}

template <typename T>
vec<T> vec<T>::operator*(double scalar) const
{
    vec result(size);
    for (int i = 0; i < size; i++)
    {
        result.arr1[i] = arr1[i] * scalar;
    }
    return result;
}

//----------------VECTOR DIVISON BY SCALER-------------------------
template <typename T>
vec<T> &vec<T>::operator/=(double scalar)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < size; ++i)
    {
        arr1[i] /= scalar;
    }
    return *this; // Return a reference to the modified vector
}

template <typename T>
vec<T> vec<T>::operator/(double scalar) const
{
    vec<T> result(size);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < size; i++)
    {
        result.arr1[i] = arr1[i] / scalar;
    }
    return result;
}
//----------------------------------------------------------------------

template <typename T>
void vec<T>::display() const
{
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "-------------Vector display----------------" << std::endl;
    for (int i = 0; i < size; i++)
    {
        std::cout << arr1[i] << "\t";
    }
    std::cout << std::endl;
    std::cout << "-------------------------------------------" << std::endl;
}



template <typename T>
void vec<T>::display(const std::string &name) const
{
    std::cout << std::fixed << std::setprecision(2);
 
    std::cout<<"displaying vector :"<<name<<std::endl;
 
    for (int i = 0; i < size; i++)

    {
        std::cout << arr1[i] << "\t";
    }
    std::cout << std::endl;
    std::cout << "-------------------------------------------" << std::endl;
}

template <typename T>
void vec<T>::set(double value)
{
    std::fill(arr1, arr1 + size, value);
}

template <typename T>
inline T& vec<T>::operator()(int n)
{
    // Check for out-of-bounds access in debug mode
    #ifdef SLAP_BOUNDS_CHECK
    if (n < 0 || n >= size)
    {
        throw std::out_of_range("Vector subscript out of bounds");
    }
    #endif

    return arr1[n];
}


template <typename T>
inline const T& vec<T>::operator()(int n) const
{
    // Check for out-of-bounds access in debug mode
    #ifdef SLAP_BOUNDS_CHECK
    if (n < 0 || n >= size)
    {
        throw std::out_of_range("Vector subscript out of bounds");
    }
    #endif

    return arr1[n];
}

template <typename T>
double vec<T>::norm() const
{
    return std::sqrt((*this) * (*this));
}

template <typename T>
int vec<T>::getSize() const
{
    return size;
}

template <typename T>
vec<T>::~vec()
{
    delete[] arr1;
}

template <typename T>
vec<T>::vec(vec&& other) noexcept : size(other.size), arr1(other.arr1)
{
    other.arr1 = nullptr;
    other.size = 0;
}

template <typename T>
vec<T>& vec<T>::operator=(vec&& other) noexcept
{
    if (this != &other)
    {
        delete[] arr1;

        size = other.size;
        arr1 = other.arr1;

        other.arr1 = nullptr;
        other.size = 0;
    }
    return *this;
}

template <typename T>
void vec<T>::clear()
{
    (*this) = 0;
}


//type defined
using Matrixd = Matrix<double>;
using Matrixf = Matrix<float>;
using Matrixi = Matrix<int>;

using vecd = vec<double>;
using vecf = vec<float>;
using veci = vec<int>;
using vec2d = vec<vec<double>>;
using vec2f = vec<vec<float>>;
using vec2i = vec<vec<int>>;



}


